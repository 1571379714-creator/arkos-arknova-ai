//! Marine Worlds aquarium allocations, housing sources, reef chains, symbiosis, sawing, glide,
//! pouch, trade, shark attack, scuba, and hunter proof (`arknova/marine.py`).

use crate::abilities;
use crate::actions::animals as animals_act;
use crate::data::{AccommodationKind, AnimalAbility, CardDef, GameData};
use crate::effects as E;
use crate::ids::{BldgId, BuildingKind, CardId, CardType, Icon, ResourceKind, Terrain};
use crate::state::{
    ActionKey, Frame, GameState, MarineEffectItem, MarineEffectOp, MarineEffectSource, Player,
};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};

pub type TankAlloc = SmallVec<[(BldgId, u8); 3]>;

#[derive(Copy, Clone, Debug)]
struct Tank {
    id: BldgId,
    limit: u8,
    used: u8,
}

fn gen_tank_splits(
    eligible: &[Tank],
    idx: usize,
    rem: u8,
    cur: &mut TankAlloc,
    out: &mut Vec<TankAlloc>,
) {
    if idx == eligible.len() {
        if rem == 0 {
            out.push(cur.clone());
        }
        return;
    }
    let t = eligible[idx];
    let avail = t.limit.saturating_sub(t.used);
    let max_put = rem.min(avail);
    // Exact order matching Python `itertools.product(*(range(min(cap, avail) + 1) ...))`!
    for n in 0..=max_put {
        if n > 0 {
            cur.push((t.id, n));
        }
        gen_tank_splits(eligible, idx + 1, rem - n, cur, out);
        if n > 0 {
            cur.pop();
        }
    }
}

pub fn aquarium_allocations(
    player: &Player,
    card: &CardDef,
    release: bool,
    exclude: Option<BldgId>,
    freed: &[(BldgId, u8)],
    data: &GameData,
) -> Vec<TankAlloc> {
    let Some(acc) = card
        .accommodations
        .iter()
        .find(|a| a.kind == AccommodationKind::Aquarium)
    else {
        return Vec::new();
    };
    let ignore_terrain = player.has_card(data.special.c219);
    let mut eligible: SmallVec<[Tank; 3]> = SmallVec::new();
    for b in &player.zoo.buildings {
        let Some(limit) = b.kind.tank_limit() else {
            continue;
        };
        if exclude == Some(b.id) {
            continue;
        }
        let refunded: u8 = freed
            .iter()
            .filter(|&&(bid, _)| bid == b.id)
            .map(|&(_, n)| n)
            .sum();
        let used_adj = b.used.saturating_sub(refunded);
        let eff_used = if release {
            limit.saturating_sub(used_adj)
        } else {
            used_adj
        };
        let water = if ignore_terrain {
            card.enc_water
        } else {
            player
                .zoo
                .adjacent_terrain(&data.map(player.zoo.map_id).bits, b.cells, Terrain::Water)
        };
        let rock = if ignore_terrain {
            card.enc_rock
        } else {
            player
                .zoo
                .adjacent_terrain(&data.map(player.zoo.map_id).bits, b.cells, Terrain::Rock)
        };
        if water >= card.enc_water && rock >= card.enc_rock {
            eligible.push(Tank {
                id: b.id,
                limit,
                used: eff_used,
            });
        }
    }
    if acc.capacity == 0 {
        return eligible.iter().map(|t| smallvec![(t.id, 0)]).collect();
    }
    let mut out = Vec::new();
    let mut cur = TankAlloc::new();
    gen_tank_splits(&eligible, 0, acc.capacity, &mut cur, &mut out);
    out
}

pub fn change_aquarium_load(player: &mut Player, allocation: &[(BldgId, u8)], direction: i8) {
    for &(bid, cnt) in allocation {
        let b = &mut player.zoo.buildings[bid as usize];
        if direction >= 0 {
            b.used += cnt;
        } else {
            b.used = b.used.saturating_sub(cnt);
        }
    }
}

pub fn housing_sources(
    player: &Player,
    card: &CardDef,
    exclude: Option<BldgId>,
    data: &GameData,
) -> Vec<(Option<BldgId>, TankAlloc)> {
    if player.is_rescued(card.id) {
        return Vec::new();
    }
    let mut special: Vec<TankAlloc> = aquarium_allocations(player, card, true, exclude, &[], data);
    for entry in &card.accommodations {
        let bkind = match entry.kind {
            AccommodationKind::PettingZoo => BuildingKind::PettingZoo,
            AccommodationKind::ReptileHouse => BuildingKind::ReptileHouse,
            AccommodationKind::Aviary => BuildingKind::Aviary,
            AccommodationKind::Aquarium => continue,
        };
        for b in &player.zoo.buildings {
            if exclude != Some(b.id)
                && b.kind == bkind
                && b.used >= entry.capacity
                && animals_act::terrain_ok(player, b.cells, card, data)
            {
                special.push(smallvec![(b.id, entry.capacity)]);
            }
        }
    }
    if !special.is_empty() {
        return special.into_iter().map(|a| (None, a)).collect();
    }
    let occupied: SmallVec<[BldgId; 16]> = player
        .zoo
        .buildings
        .iter()
        .filter(|b| {
            b.kind == BuildingKind::Enclosure
                && b.occupied
                && animals_act::enclosure_capacity(player, b, data) >= card.size
        })
        .map(|b| b.id)
        .collect();
    let terrain_matched: SmallVec<[BldgId; 16]> = occupied
        .iter()
        .copied()
        .filter(|&bid| {
            animals_act::terrain_ok(player, player.zoo.buildings[bid as usize].cells, card, data)
        })
        .collect();
    let eligible = if !terrain_matched.is_empty() {
        &terrain_matched
    } else {
        &occupied
    };
    if eligible.is_empty() {
        return vec![(None, TankAlloc::new())];
    }
    let smallest = eligible
        .iter()
        .map(|&bid| {
            animals_act::enclosure_capacity(player, &player.zoo.buildings[bid as usize], data)
        })
        .min()
        .unwrap();
    eligible
        .iter()
        .copied()
        .filter(|&bid| {
            animals_act::enclosure_capacity(player, &player.zoo.buildings[bid as usize], data)
                == smallest
        })
        .map(|bid| (Some(bid), TankAlloc::new()))
        .collect()
}

pub fn free_housing(
    player: &mut Player,
    card_id: CardId,
    ordinary: Option<BldgId>,
    allocation: &[(BldgId, u8)],
) {
    if let Some(ord) = ordinary {
        player.zoo.buildings[ord as usize].occupied = false;
        player.housing.retain(|entry| entry.1 != ord);
    }
    change_aquarium_load(player, allocation, -1);
    player.remove_housing(card_id);
    player.remove_aquarium_animal(card_id);
}

pub fn queue_animal_effects(
    state: &mut GameState,
    p: u8,
    card_id: CardId,
    extra_payment: bool,
    marked_reputation: bool,
    data: &GameData,
) {
    let card = data.card(card_id);
    let mut program: Vec<(MarineEffectSource, AnimalAbility)> = Vec::with_capacity(8);
    if extra_payment {
        program.push((
            MarineEffectSource::Static("animals_3"),
            AnimalAbility::Appeal(1),
        ));
    }
    if marked_reputation {
        program.push((
            MarineEffectSource::Static("animals_4"),
            AnimalAbility::Reputation(1),
        ));
    }
    if card.appeal != 0 {
        program.push((
            MarineEffectSource::Card(card_id),
            AnimalAbility::Appeal(card.appeal),
        ));
    }
    if card.conservation != 0 {
        program.push((
            MarineEffectSource::Card(card_id),
            AnimalAbility::Conservation(card.conservation),
        ));
    }
    if card.reputation != 0 {
        program.push((
            MarineEffectSource::Card(card_id),
            AnimalAbility::Reputation(card.reputation),
        ));
    }
    for &ab in card.active_marine_abilities(state.peaceful) {
        program.push((MarineEffectSource::Card(card_id), ab));
    }

    if E::collecting_marine_effects(state, p) {
        if card.reef_dweller {
            let zc = state.players[p as usize].zoo_cards.clone();
            for src in zc {
                if state.players[p as usize].is_rescued(src) {
                    continue;
                }
                for &rab in &data.card(src).reef_abilities {
                    program.push((MarineEffectSource::Card(src), rab));
                }
            }
        }
        let c561 = data.special.c561;
        for (source, ab) in program {
            if matches!(ab, AnimalAbility::FlockAnimal(_)) {
                continue;
            }
            if card_id == c561
                && source == MarineEffectSource::Card(c561)
                && !state.merge_effect_choices
            {
                // Exact match to `marine.py:242-248` for Promo #561 Capybara!
                let prev = state.marine_collector.take();
                abilities::execute_ability(state, p, source, ab, data);
                state.marine_collector = prev;
            } else if ab.is_after_action() {
                abilities::execute_ability(state, p, source, ab, data);
            } else {
                match ab {
                    AnimalAbility::Appeal(v) => {
                        E::collect_marine_item(
                            state,
                            p,
                            MarineEffectItem {
                                source,
                                op: MarineEffectOp::Gain {
                                    kind: ResourceKind::Appeal,
                                    amount: v,
                                },
                            },
                        );
                    }
                    AnimalAbility::Conservation(v) => {
                        // Reef `conservation_point` goes through `animal_effect` (identical execution/key)
                        // Printed card conservation goes through `gain`
                        E::collect_marine_item(
                            state,
                            p,
                            MarineEffectItem {
                                source,
                                op: MarineEffectOp::Gain {
                                    kind: ResourceKind::Conservation,
                                    amount: v,
                                },
                            },
                        );
                    }
                    AnimalAbility::Reputation(v) => {
                        E::collect_marine_item(
                            state,
                            p,
                            MarineEffectItem {
                                source,
                                op: MarineEffectOp::Gain {
                                    kind: ResourceKind::Reputation,
                                    amount: v,
                                },
                            },
                        );
                    }
                    other => {
                        E::collect_marine_item(
                            state,
                            p,
                            MarineEffectItem {
                                source,
                                op: MarineEffectOp::AnimalEffect(other),
                            },
                        );
                    }
                }
            }
        }
        return;
    }

    if card.reef_dweller {
        state.push(Frame::MarineReefGroup { player: p });
    }
    for (source, ab) in program.into_iter().rev() {
        state.push(Frame::MarineEffectItem {
            player: p,
            item: MarineEffectItem {
                source,
                op: MarineEffectOp::AnimalEffect(ab),
            },
        });
    }
}

pub fn reef_group_resolve(state: &mut GameState, p: u8, data: &GameData) {
    let zc = state.players[p as usize].zoo_cards.clone();
    let mut reef: Vec<MarineEffectItem> = Vec::new();
    for src in zc {
        if state.players[p as usize].is_rescued(src) {
            continue;
        }
        for &rab in &data.card(src).reef_abilities {
            let source = MarineEffectSource::Card(src);
            if rab.is_after_action() {
                abilities::execute_ability(state, p, source, rab, data);
            } else {
                reef.push(MarineEffectItem {
                    source,
                    op: MarineEffectOp::AnimalEffect(rab),
                });
            }
        }
    }
    if reef.len() == 1 {
        let item = reef.pop().unwrap();
        E::run_marine_effect_item(state, p, item, data);
    } else if !reef.is_empty() {
        state.push(Frame::MarineReefOrder {
            player: p,
            items: reef,
            is_collector_items: false,
        });
    }
}

pub fn open_symbiosis(
    state: &mut GameState,
    p: u8,
    source: CardId,
    trail: SmallVec<[CardId; 8]>,
    data: &GameData,
) {
    let mut choices: Vec<(CardId, usize)> = Vec::new();
    for &cid in &state.players[p as usize].zoo_cards {
        if cid == source || state.players[p as usize].is_rescued(cid) {
            continue;
        }
        let card = data.card(cid);
        if !card.tags.contains(&Icon::SeaAnimal) {
            continue;
        }
        for (i, &ab) in card.active_marine_abilities(state.peaceful).iter().enumerate() {
            if !matches!(ab, AnimalAbility::Symbiosis) || !trail.contains(&cid) {
                choices.push((cid, i));
            }
        }
    }
    if !choices.is_empty() {
        state.push(Frame::MarineSymbiosis {
            player: p,
            source,
            trail,
            choices,
        });
    }
}

pub fn symbiosis_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::MarineSymbiosis {
        player: p,
        source,
        mut trail,
        ..
    } = frame
    else {
        unreachable!()
    };
    let ActionKey::Copy(cid, idx) = *option else {
        panic!("bad option {option:?} for MarineSymbiosis");
    };
    let ab = data.card(cid).active_marine_abilities(state.peaceful)[idx];
    if matches!(ab, AnimalAbility::Symbiosis) {
        trail.push(cid);
        open_symbiosis(state, p, source, trail, data);
    } else {
        abilities::execute_ability(state, p, MarineEffectSource::Card(source), ab, data);
    }
}

pub fn shark_targets(
    state: &GameState,
    p: u8,
    data: &GameData,
) -> SmallVec<[CardId; T::DISPLAY_SIZE]> {
    let mut out = SmallVec::new();
    for i in E::cards_in_range(state, p) {
        if let Some(cid) = state.display[i as usize] {
            if data.card(cid).card_type == CardType::Animal {
                out.push(cid);
            }
        }
    }
    out
}

pub fn shark_options(state: &GameState, p: u8, count: usize, data: &GameData) -> Vec<ActionKey> {
    let targets = shark_targets(state, p, data);
    if targets.is_empty() {
        return vec![ActionKey::Skip];
    }
    let k = targets.len().min(count);
    let mut out = Vec::new();
    let mut cur: SmallVec<[CardId; 2]> = SmallVec::new();
    fn gen_c(
        targets: &[CardId],
        start: usize,
        k: usize,
        cur: &mut SmallVec<[CardId; 2]>,
        out: &mut Vec<ActionKey>,
    ) {
        if cur.len() == k {
            out.push(ActionKey::SharkAttack(cur.clone()));
            return;
        }
        let rem = k - cur.len();
        for i in start..=(targets.len() - rem) {
            cur.push(targets[i]);
            gen_c(targets, i + 1, k, cur, out);
            cur.pop();
        }
    }
    gen_c(&targets, 0, k, &mut cur, &mut out);
    out
}

pub fn shark_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::SharkAttack(ref chosen) = *option else {
        return;
    };
    let total: i32 = chosen.iter().map(|&c| data.card(c).appeal).sum();
    for i in 0..T::DISPLAY_SIZE {
        if let Some(cid) = state.display[i] {
            if chosen.contains(&cid) {
                E::discard_from_display(state, i, false, data);
            }
        }
    }
    E::gain(
        state,
        p,
        ResourceKind::Appeal,
        total / 2,
        MarineEffectSource::Static("gain"),
        data,
    );
}

pub fn trade_options(state: &GameState, p: u8) -> Vec<ActionKey> {
    let pl = &state.players[p as usize];
    let mut out = vec![ActionKey::Skip];
    if pl.xtokens > 0 {
        out.push(ActionKey::XForMoney);
    }
    if pl.money >= 5 && pl.xtokens < T::MAX_XTOKENS {
        out.push(ActionKey::MoneyForX);
    }
    out
}

pub fn trade_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let pl = &mut state.players[frame.player() as usize];
    match *option {
        ActionKey::XForMoney => {
            pl.xtokens -= 1;
            pl.money += 5;
        }
        ActionKey::MoneyForX => {
            pl.money -= 5;
            pl.xtokens += 1;
        }
        _ => {}
    }
}

pub fn sawing_options(state: &GameState, p: u8) -> Vec<ActionKey> {
    let mut out: Vec<ActionKey> = state.players[p as usize]
        .zoo
        .buildings
        .iter()
        .filter(|b| b.kind == BuildingKind::Enclosure && !b.occupied)
        .map(|b| ActionKey::Sawing(b.cells))
        .collect();
    out.push(ActionKey::Skip);
    out
}

pub fn sawing_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::Sawing(mask) = *option else {
        return;
    };
    let first_cell = mask.trailing_zeros() as usize;
    let bid = state.players[p as usize].zoo.cell_owner[first_cell];
    let cap = animals_act::enclosure_capacity(
        &state.players[p as usize],
        &state.players[p as usize].zoo.buildings[bid as usize],
        data,
    ) as i32;
    E::gain(
        state,
        p,
        ResourceKind::Money,
        2 * cap,
        MarineEffectSource::Static("gain"),
        data,
    );
    let mid = state.map_id_for(p);
    state.players[p as usize]
        .zoo
        .remove_empty_enclosure(&data.map(mid).bits, bid);
}

pub fn hand_subsets_glide(
    state: &GameState,
    p: u8,
    count: usize,
    data: &GameData,
) -> Vec<ActionKey> {
    let mut hand = state.players[p as usize].hand.clone();
    hand.sort_by_key(|&c| data.lex_rank(c));
    let max_n = count.min(hand.len());
    let mut out = Vec::new();
    let mut cur: SmallVec<[CardId; 3]> = SmallVec::new();
    fn gen_s(
        hand: &[CardId],
        start: usize,
        k: usize,
        cur: &mut SmallVec<[CardId; 3]>,
        out: &mut Vec<ActionKey>,
    ) {
        if cur.len() == k {
            out.push(ActionKey::Glide(cur.clone()));
            return;
        }
        let rem = k - cur.len();
        for i in start..=(hand.len() - rem) {
            cur.push(hand[i]);
            gen_s(hand, i + 1, k, cur, out);
            cur.pop();
        }
    }
    for n in 0..=max_n {
        gen_s(&hand, 0, n, &mut cur, &mut out);
    }
    out
}

pub fn glide_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::Glide(ref chosen) = *option else {
        panic!("bad option {option:?} for MarineGlide");
    };
    let mut sea_count = 0usize;
    for &cid in chosen {
        sea_count += data
            .card(cid)
            .tags
            .iter()
            .filter(|&&t| t == Icon::SeaAnimal)
            .count();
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
    }
    for _ in 0..sea_count {
        state.push(Frame::MarineGlideReward { player: p });
    }
}

pub fn glide_reward_options(state: &GameState, p: u8, data: &GameData) -> Vec<ActionKey> {
    let mut out = vec![ActionKey::Reputation, ActionKey::Appeal];
    if E::free_build_options(state, p, &[(BuildingKind::Kiosk, 1)], data).len() > 1 {
        out.push(ActionKey::Kiosk);
    }
    out
}

pub fn glide_reward_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    match *option {
        ActionKey::Kiosk => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::Kiosk, 1)],
                left: 0,
            });
        }
        ActionKey::Appeal => {
            E::gain(
                state,
                p,
                ResourceKind::Appeal,
                2,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::Reputation => {
            E::gain(
                state,
                p,
                ResourceKind::Reputation,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        _ => panic!("bad option {option:?} for MarineGlideReward"),
    }
}

pub fn hand_subsets_pouch(
    state: &GameState,
    p: u8,
    count: usize,
    data: &GameData,
) -> Vec<ActionKey> {
    let mut hand = state.players[p as usize].hand.clone();
    hand.sort_by_key(|&c| data.lex_rank(c));
    let max_n = count.min(hand.len());
    let mut out = Vec::new();
    let mut cur: SmallVec<[CardId; 2]> = SmallVec::new();
    fn gen_p(
        hand: &[CardId],
        start: usize,
        k: usize,
        cur: &mut SmallVec<[CardId; 2]>,
        out: &mut Vec<ActionKey>,
    ) {
        if cur.len() == k {
            out.push(ActionKey::Tuck(cur.clone()));
            return;
        }
        let rem = k - cur.len();
        for i in start..=(hand.len() - rem) {
            cur.push(hand[i]);
            gen_p(hand, i + 1, k, cur, out);
            cur.pop();
        }
    }
    for n in 0..=max_n {
        gen_p(&hand, 0, n, &mut cur, &mut out);
    }
    out
}

pub fn pouch_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::MarinePouch {
        player: p, source, ..
    } = frame
    else {
        unreachable!()
    };
    let ActionKey::Tuck(ref chosen) = *option else {
        panic!("bad option {option:?} for MarinePouch");
    };
    if !chosen.is_empty() {
        for &cid in chosen {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == cid).unwrap();
            hand.remove(pos);
        }
        state.players[p as usize].add_pouch_cards(source, chosen);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PouchTuck {
                player: p,
                source: Some(source),
                count: chosen.len() as u8,
            }
        });
        E::gain(
            state,
            p,
            ResourceKind::Appeal,
            2 * (chosen.len() as i32),
            MarineEffectSource::Static("gain"),
            data,
        );
    }
}

pub fn scuba_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let Frame::MarineScuba { player: p, cards } = frame else {
        unreachable!()
    };
    let ActionKey::TakeCard(taken) = *option else {
        panic!("bad option {option:?} for MarineScuba");
    };
    E::to_hand(state, p, taken, true);
    for c in cards {
        if c != taken {
            state.discard.push(c);
        }
    }
}

pub fn hunter_offer_resolve(state: &mut GameState, p: u8, count: usize, data: &GameData) {
    let has_animal = state.players[p as usize]
        .hand
        .iter()
        .any(|&c| data.card(c).card_type == CardType::Animal);
    if !has_animal {
        state.push(Frame::MarineHunterProof { player: p, count });
    }
}

pub fn hunter_proof_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::MarineHunterProof { player: p, count } = frame else {
        unreachable!()
    };
    if matches!(option, ActionKey::Reveal) {
        {
            let pl = &mut state.players[p as usize];
            for &c in &pl.hand {
                if !pl.public_hand.contains(&c) {
                    pl.public_hand.push(c);
                }
            }
        }
        crate::public_events::mark_hidden_reveal(state);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::RevealAllHand {
                player: p,
                cards: state.players[p as usize].hand.clone(),
            }
        });
        E::run_hunter(state, p, count, data);
    }
}
