//! Shared game effects, track bonuses, display/waves, buildings, marine effect collector,
//! break income ordering, and shared choice/auto frames (`arknova/effects.py` + `map_rules.py` + `marine.py` subset).

use crate::abilities;
use crate::actions::relocate;
use crate::data::{AnimalAbility, GameData, MapReward, ProjectEffectSpec};
use crate::ids::{
    ActionKind, BldgId, BonusTile, BuildingKind, CardId, CardType, Continent, ContinentReward,
    Icon, PlacementBonus, ResourceKind, Terrain, TokenKind, University,
};
use crate::scoring;
use crate::sponsors;
use crate::state::{
    ActionKey, BreakIncomeItem, BuildVerb, DevRewardKind, Frame, GameState, MarineEffectItem,
    MarineEffectOp, MarineEffectSource, ProjectProgramItem,
};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};

// ---- Marine effect collector ------------------------------------------------

#[inline]
pub fn collecting_marine_effects(state: &GameState, p: u8) -> bool {
    state.is_marine() && matches!(state.marine_collector, Some((owner, _)) if owner == p)
}

pub fn collect_marine_item(state: &mut GameState, p: u8, item: MarineEffectItem) -> bool {
    if !state.is_marine() {
        return false;
    }
    if let Some((owner, ref mut bucket)) = state.marine_collector {
        if owner == p {
            bucket.push(item);
            return true;
        }
    }
    false
}

/// Rust equivalent of Python's `with collect_marine_effects(state, p, always_defer=...)`.
pub fn with_marine_collector<F: FnOnce(&mut GameState)>(
    state: &mut GameState,
    p: u8,
    always_defer: bool,
    data: &GameData,
    f: F,
) {
    if !state.is_marine() || collecting_marine_effects(state, p) {
        f(state);
        return;
    }
    let prev = state.marine_collector.replace((p, Vec::new()));
    f(state);
    let bucket = state
        .marine_collector
        .take()
        .map(|(_, b)| b)
        .unwrap_or_default();
    state.marine_collector = prev;
    if !bucket.is_empty() {
        queue_marine_effects(state, p, bucket, always_defer, data);
    }
}

pub fn queue_marine_effects(
    state: &mut GameState,
    p: u8,
    mut items: Vec<MarineEffectItem>,
    always_defer: bool,
    data: &GameData,
) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 && !always_defer {
        let item = items.pop().unwrap();
        run_marine_effect_item(state, p, item, data);
        return;
    }
    if items.len() == 1 {
        let item = items.pop().unwrap();
        state.push(Frame::MarineEffectItem { player: p, item });
        return;
    }
    state.push(Frame::MarineReefOrder {
        player: p,
        items,
        is_collector_items: true,
    });
}

fn marine_pure_gain(
    state: &GameState,
    p: u8,
    item: &MarineEffectItem,
    data: &GameData,
) -> Option<SmallVec<[(ResourceKind, i32); 2]>> {
    match &item.op {
        MarineEffectOp::Gain { kind, amount } => Some(smallvec![(*kind, *amount)]),
        MarineEffectOp::MapReward(r) => r.pure_gain().map(|g| smallvec![g]),
        MarineEffectOp::IconTrigger(cid) if *cid == data.special.c262 => Some(smallvec![
            (ResourceKind::Appeal, 1),
            (ResourceKind::Money, 2)
        ]),
        MarineEffectOp::AnimalEffect(ab) => match ab {
            AnimalAbility::Money(v) => Some(smallvec![(ResourceKind::Money, *v)]),
            AnimalAbility::Appeal(v) => Some(smallvec![(ResourceKind::Appeal, *v)]),
            AnimalAbility::Conservation(v) => Some(smallvec![(ResourceKind::Conservation, *v)]),
            AnimalAbility::Reputation(v) => Some(smallvec![(ResourceKind::Reputation, *v)]),
            AnimalAbility::PettingZooAnimal => {
                let pets = state.players[p as usize].icons(data)[Icon::Pet.idx()] as i32;
                Some(smallvec![(ResourceKind::Appeal, 3 * pets)])
            }
            AnimalAbility::WaterAffinity(v) => {
                if let MarineEffectSource::Card(src) = item.source {
                    let player = &state.players[p as usize];
                    if let Some((bid, _)) = player.housing_of(src) {
                        let bld = &player.zoo.buildings[bid as usize];
                        let amt = if player.zoo.adjacent_terrain(
                            &data.map(player.zoo.map_id).bits,
                            bld.cells,
                            Terrain::Water,
                        ) > 0
                        {
                            *v
                        } else {
                            0
                        };
                        return Some(smallvec![(ResourceKind::Appeal, amt)]);
                    }
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

/// Map 4a (Commercial Harbor): active iff connecting building space is covered.
#[inline]
pub fn harbor_active(state: &GameState, p: u8, data: &GameData) -> bool {
    let m = data.map(state.map_id_for(p)).harbor_act_mask;
    m != 0 && (state.players[p as usize].zoo.occ_mask & m) != 0
}

/// Map 6a (Research Institute): +1 animal condition allowance once connecting space is covered.
#[inline]
pub fn institute_active(state: &GameState, p: u8, data: &GameData) -> bool {
    let m = data.map(state.map_id_for(p)).institute_act_mask;
    m != 0 && (state.players[p as usize].zoo.occ_mask & m) != 0
}

/// Map 8a (Hollywood Hills): -1 sponsor level once all 3 `H` spaces are covered.
#[inline]
pub fn hollywood_level_delta(state: &GameState, p: u8, data: &GameData) -> i32 {
    let m = data.map(state.map_id_for(p)).hollywood_mask;
    if m != 0 && (state.players[p as usize].zoo.occ_mask & m) == m {
        -1
    } else {
        0
    }
}

/// Flat break-income money from Map 5a (Park Restaurant) and Map 7a (Ice Cream Parlors).
#[inline]
pub fn flat_map_income_amount(state: &GameState, p: u8, data: &GameData) -> i32 {
    let map_def = data.map(state.map_id_for(p));
    let player = &state.players[p as usize];
    let mut total = 2 * (player.stored_cards.len() as i32);
    if map_def.restaurant_adj_mask != 0 {
        total += (player.zoo.occ_mask & map_def.restaurant_adj_mask).count_ones() as i32;
    }
    if map_def.ice_cream_mask != 0
        && (player.zoo.occ_mask & map_def.ice_cream_mask) == map_def.ice_cream_mask
    {
        total += player.zoo.count(BuildingKind::Kiosk) as i32;
    }
    total
}

/// Map 2a (Outdoor Areas): standard enclosures adjacent to the outdoor space gain `extra_size = 2`.
#[inline]
pub fn apply_outdoor_area(state: &mut GameState, p: u8, bid: BldgId, data: &GameData) {
    let map_def = data.map(state.map_id_for(p));
    if map_def.outdoor_area_mask == 0 {
        return;
    }
    let b = &mut state.players[p as usize].zoo.buildings[bid as usize];
    if b.kind == BuildingKind::Enclosure {
        let adj = (map_def.bits.neighbors_of_mask(b.cells) & map_def.outdoor_area_mask) != 0;
        b.extra_size = if adj { 2 } else { 0 };
    }
}

/// Generic `sponsor_rules.reveal_until`: reveals from deck until predicate matches (reshuffling discard at most once),
/// putting misses into discard and match into hand publicly.
pub fn reveal_until<F: Fn(CardId) -> bool>(state: &mut GameState, p: u8, pred: F) -> Option<CardId> {
    let mut revealed: Vec<CardId> = Vec::new();
    let mut found: Option<CardId> = None;
    let mut reshuffled = false;
    loop {
        if state.deck.is_empty() {
            if reshuffled || state.discard.is_empty() {
                break;
            }
            std::mem::swap(&mut state.deck, &mut state.discard);
            state.rng.shuffle(&mut state.deck);
            crate::public_events::mark_hidden_reveal(state);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::DeckReshuffled
            });
            reshuffled = true;
        }
        let cid = state.deck.pop().unwrap();
        crate::public_events::mark_hidden_reveal(state);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::DeckPopped
        });
        if pred(cid) {
            found = Some(cid);
            break;
        }
        revealed.push(cid);
    }
    state.discard.extend(revealed);
    if let Some(cid) = found {
        to_hand(state, p, cid, true);
    }
    found
}

/// Map 8 / 8a (Hollywood Hills) reveal-until-sponsor (`sponsor_rules.reveal_until`).
pub fn reveal_until_sponsor(state: &mut GameState, p: u8, data: &GameData) {
    reveal_until(state, p, |cid| data.card(cid).card_type == CardType::Sponsor);
}

pub fn equivalent_gains(
    state: &GameState,
    p: u8,
    gains: &[(ResourceKind, i32)],
    data: &GameData,
) -> bool {
    let player = &state.players[p as usize];
    if !player.stored_cards.is_empty()
        || player.has_track_tile(BonusTile::Sponsor)
        || player.has_track_tile(BonusTile::ExtraShift1)
        || (!player.hand.is_empty()
            && harbor_active(state, p, data)
            && !state.turn_flags.harbor_used)
    {
        return false;
    }
    let has_sp_bonus = state
        .turn
        .as_ref()
        .and_then(|t| t.sponsors_income_bonus)
        .is_some_and(|(owner, _)| owner == p);
    for &(kind, amount) in gains {
        if amount <= 0 {
            return false;
        }
        match kind {
            ResourceKind::Money => {
                if has_sp_bonus {
                    return false;
                }
            }
            ResourceKind::Appeal | ResourceKind::XToken => {}
            _ => return false,
        }
    }
    true
}

pub fn marine_reef_order_options(
    state: &GameState,
    player: u8,
    items: &[MarineEffectItem],
    is_collector_items: bool,
    data: &GameData,
) -> Vec<ActionKey> {
    if state.merge_effect_choices && items.len() > 1 {
        let mut gains: SmallVec<[(ResourceKind, i32); 8]> = SmallVec::new();
        let mut all_ok = true;
        for it in items {
            if is_collector_items {
                if let Some(gs) = marine_pure_gain(state, player, it, data) {
                    gains.extend(gs);
                } else {
                    all_ok = false;
                    break;
                }
            } else if let MarineEffectOp::AnimalEffect(ab) = it.op {
                match ab {
                    AnimalAbility::Money(v) => gains.push((ResourceKind::Money, v)),
                    AnimalAbility::Appeal(v) => gains.push((ResourceKind::Appeal, v)),
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && equivalent_gains(state, player, &gains, data) {
            return vec![ActionKey::Done];
        }
    }
    items
        .iter()
        .enumerate()
        .map(|(idx, it)| ActionKey::Reef {
            source: match it.source {
                MarineEffectSource::Card(c) => Some(c),
                MarineEffectSource::Static(_) => None,
            },
            idx,
        })
        .collect()
}

pub fn marine_reef_order_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().expect("MarineReefOrder frame");
    let Frame::MarineReefOrder {
        player,
        mut items,
        is_collector_items,
    } = frame
    else {
        unreachable!()
    };
    if matches!(option, ActionKey::Done) {
        if is_collector_items {
            for item in items.into_iter().rev() {
                state.push(Frame::MarineEffectItem { player, item });
            }
        } else {
            for item in items {
                run_marine_effect_item(state, player, item, data);
            }
        }
        return;
    }
    let ActionKey::Reef { idx, .. } = *option else {
        panic!("bad option {option:?} for MarineReefOrder");
    };
    let chosen = items.remove(idx);
    if !items.is_empty() {
        if is_collector_items && items.len() == 1 && state.merge_effect_choices {
            let rem = items.pop().unwrap();
            state.push(Frame::MarineEffectItem { player, item: rem });
        } else {
            state.push(Frame::MarineReefOrder {
                player,
                items,
                is_collector_items,
            });
        }
    }
    run_marine_effect_item(state, player, chosen, data);
}

pub fn run_marine_effect_item(
    state: &mut GameState,
    p: u8,
    item: MarineEffectItem,
    data: &GameData,
) {
    match item.op {
        MarineEffectOp::Gain { kind, amount } => {
            gain(state, p, kind, amount, item.source, data);
        }
        MarineEffectOp::MapReward(reward) => {
            execute_marine_map_reward(state, p, reward, data);
        }
        MarineEffectOp::RevealSponsor => {
            reveal_until_sponsor(state, p, data);
        }
        MarineEffectOp::Archaeologist => {
            state.push(Frame::Archaeologist { player: p });
        }
        MarineEffectOp::OkapiStable => {
            sponsors::run_marine_okapi(state, p, data);
        }
        MarineEffectOp::IconTrigger(cid) => {
            sponsors::run_marine_icon_trigger(state, p, cid, data);
        }
        MarineEffectOp::Clever => {
            state.push(Frame::Clever { player: p });
        }
        MarineEffectOp::SponsorImmediate(cid) => {
            sponsors::run_immediate(state, p, cid, data);
        }
        MarineEffectOp::AnimalEffect(ab) => {
            abilities::execute_ability(state, p, item.source, ab, data);
        }
        MarineEffectOp::UniversitySearch(icon) => {
            state.push(Frame::MarineUniversitySearch { player: p, icon });
        }
        MarineEffectOp::ContinentArrival(cont) => {
            offer_continent_reward(state, p, Some(cont), data);
        }
    }
}

/// Plan 9 (Geographical Zoo): offer 5-choose-1 reward for unclaimed continent(s).
pub fn offer_continent_reward(
    state: &mut GameState,
    p: u8,
    only: Option<Continent>,
    data: &GameData,
) {
    let mdef = data.map(state.map_id_for(p));
    if !mdef.has_continent_areas {
        return;
    }
    let player = &state.players[p as usize];
    let mut choices: SmallVec<[Continent; 5]> = SmallVec::new();
    for cont in Continent::ALL {
        if mdef.continent_areas[cont.idx()] != 0
            && !player.has_claimed_continent(cont)
            && only.is_none_or(|c| c == cont)
        {
            choices.push(cont);
        }
    }
    if !choices.is_empty() {
        state.push(Frame::MapContinentReward {
            player: p,
            continents: choices,
        });
    }
}

/// Plan 9 (Geographical Zoo): queue continent arrival when an animal enters/moves onto matching continent cells.
pub fn queue_continent_arrival(
    state: &mut GameState,
    p: u8,
    card_id: CardId,
    bldg_ids: &[BldgId],
    data: &GameData,
) {
    let mdef = data.map(state.map_id_for(p));
    if !mdef.has_continent_areas {
        return;
    }
    let card = data.card(card_id);
    let player = &state.players[p as usize];
    let mut footprint = 0u64;
    for &bid in bldg_ids {
        footprint |= player.zoo.buildings[bid as usize].cells;
    }
    if footprint == 0 {
        return;
    }
    let mut matched: SmallVec<[Continent; 5]> = SmallVec::new();
    for cont in Continent::ALL {
        let area_mask = mdef.continent_areas[cont.idx()];
        if area_mask != 0
            && (area_mask & footprint) != 0
            && !player.has_claimed_continent(cont)
            && card.tags.contains(&cont.to_icon())
        {
            matched.push(cont);
        }
    }
    if matched.is_empty() {
        return;
    }
    if collecting_marine_effects(state, p) {
        for cont in matched {
            collect_marine_item(
                state,
                p,
                MarineEffectItem {
                    source: MarineEffectSource::Static("map9"),
                    op: MarineEffectOp::ContinentArrival(cont),
                },
            );
        }
    } else {
        for cont in matched.into_iter().rev() {
            state.push(Frame::MapContinentArrival {
                player: p,
                continent: cont,
            });
        }
    }
}

pub fn continent_reward_effect(rew: ContinentReward) -> MapReward {
    match rew {
        ContinentReward::Reputation1 => MapReward::Gain(ResourceKind::Reputation, 1),
        ContinentReward::Money4 => MapReward::Gain(ResourceKind::Money, 4),
        ContinentReward::Appeal2 => MapReward::Gain(ResourceKind::Appeal, 2),
        ContinentReward::Clever1 => MapReward::OptionalMoveActionCard(1),
        ContinentReward::FreeKioskOrPavilion => {
            MapReward::OptionalChooseBuild(BuildingKind::Kiosk, 1, BuildingKind::Pavilion, 1)
        }
    }
}

pub fn after_finishing(state: &mut GameState, frame: Frame) {
    if let Some(ref mut turn) = state.turn {
        turn.after.push(frame);
    } else {
        state.push(frame);
    }
}

// ---- Deck and display -------------------------------------------------------

pub fn draw_from_deck(state: &mut GameState) -> Option<CardId> {
    if state.deck.is_empty() {
        std::mem::swap(&mut state.deck, &mut state.discard);
        state.rng.shuffle(&mut state.deck);
        crate::public_events::mark_hidden_reveal(state);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::DeckReshuffled
        });
    }
    let popped = state.deck.pop();
    if popped.is_some() {
        crate::public_events::mark_hidden_reveal(state);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::DeckPopped
        });
    }
    popped
}

pub fn to_hand(state: &mut GameState, p: u8, card: CardId, public: bool) {
    let player = &mut state.players[p as usize];
    player.hand.push(card);
    if public && !player.public_hand.contains(&card) {
        player.public_hand.push(card);
    }
    if public {
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PublicToHand { player: p, card }
        });
    }
}

pub fn cards_in_range(state: &GameState, p: u8) -> SmallVec<[u8; T::DISPLAY_SIZE]> {
    let folders = T::reputation_folders(state.players[p as usize].reputation);
    let mut out = SmallVec::new();
    for (i, slot) in state.display.iter().enumerate().take(folders) {
        if slot.is_some() {
            out.push(i as u8);
        }
    }
    out
}

pub fn display_departure(state: &mut GameState, card_id: CardId, discard: bool, data: &GameData) {
    if let Some(owner) = state.pop_display_mark(card_id) {
        if discard {
            to_hand(state, owner, card_id, true);
        } else {
            gain(
                state,
                owner,
                ResourceKind::Money,
                2,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
    } else if discard {
        state.discard.push(card_id);
    }
}

pub fn take_from_display(state: &mut GameState, index: usize, data: &GameData) -> CardId {
    let card_id = state.display[index]
        .take()
        .expect("take_from_display on empty slot");
    display_departure(state, card_id, false, data);
    card_id
}

pub fn discard_from_display(
    state: &mut GameState,
    index: usize,
    refill_first: bool,
    data: &GameData,
) {
    let card_id = state.display[index]
        .take()
        .expect("discard_from_display on empty slot");
    if refill_first {
        refill_display(state, false, data);
    }
    display_departure(state, card_id, true, data);
}

pub fn refill_display(state: &mut GameState, opening: bool, data: &GameData) {
    let mut kept: SmallVec<[CardId; T::DISPLAY_SIZE]> =
        state.display.iter().copied().flatten().collect();
    if state.is_marine() && !opening {
        for _ in 0..10_000 {
            let mut waves = 0usize;
            while kept.len() < T::DISPLAY_SIZE {
                let Some(card) = draw_from_deck(state) else {
                    break;
                };
                kept.push(card);
                if data.card(card).wave {
                    waves += 1;
                }
            }
            if waves == 0 {
                break;
            }
            let batch: SmallVec<[CardId; T::DISPLAY_SIZE]> = kept.drain(..waves).collect();
            for cid in batch {
                display_departure(state, cid, true, data);
            }
        }
    } else {
        while kept.len() < T::DISPLAY_SIZE {
            let Some(card) = draw_from_deck(state) else {
                break;
            };
            kept.push(card);
        }
    }
    state.display = [None; T::DISPLAY_SIZE];
    for (i, cid) in kept.into_iter().enumerate() {
        state.display[i] = Some(cid);
    }
}

pub fn advance_break(state: &mut GameState, p: u8, steps: i32, data: &GameData) {
    if state.break_by.is_some() || steps <= 0 {
        return;
    }
    let break_max = T::break_track(state.n_players());
    state.break_pos = (state.break_pos + steps).min(break_max);
    if state.break_pos >= break_max {
        state.break_by = Some(p);
        gain(
            state,
            p,
            ResourceKind::XToken,
            1,
            MarineEffectSource::Static("break"),
            data,
        );
    }
}

#[inline]
pub fn is_upgraded(state: &GameState, p: u8, action: ActionKind) -> bool {
    if let Some((b_act, b_up, _)) = state.borrowed {
        if b_act == action {
            return b_up;
        }
    }
    state.players[p as usize].is_upgraded(action)
}

#[inline]
pub fn action_variant(state: &GameState, p: u8, action: ActionKind) -> u8 {
    if !state.is_marine() {
        return 0;
    }
    if let Some((b_act, _, b_var)) = state.borrowed {
        if b_act == action {
            return b_var;
        }
    }
    state.players[p as usize].action_variants[action.idx()]
}

// ---- Action card tokens -----------------------------------------------------

pub fn affected(state: &GameState, q: u8, data: &GameData) -> bool {
    let player = &state.players[q as usize];
    player.appeal >= T::INTERACTIVE_MIN_APPEAL && !player.has_card(data.special.c225)
}

#[inline]
pub fn tokens_on(state: &GameState, p: u8, action: ActionKind) -> &[TokenKind] {
    &state.players[p as usize].action_tokens[action.idx()]
}

pub fn add_action_token(
    state: &mut GameState,
    p: u8,
    action: ActionKind,
    token: TokenKind,
) -> bool {
    let held = &mut state.players[p as usize].action_tokens[action.idx()];
    if token != TokenKind::Multiplier && held.contains(&token) {
        return false;
    }
    held.push(token);
    true
}

pub fn remove_action_token(state: &mut GameState, p: u8, action: ActionKind, token: TokenKind) {
    let held = &mut state.players[p as usize].action_tokens[action.idx()];
    if let Some(pos) = held.iter().position(|&t| t == token) {
        held.remove(pos);
    }
}

pub fn has_venom(state: &GameState, p: u8) -> bool {
    state.players[p as usize]
        .action_tokens
        .iter()
        .any(|held| held.contains(&TokenKind::Venom))
}

pub fn move_action_to_front(state: &mut GameState, p: u8, action: ActionKind) {
    let slots = &mut state.players[p as usize].slots;
    if let Some(pos) = slots.iter().position(|&a| a == action) {
        slots.remove(pos);
        slots.insert(0, action);
    }
}

// ---- Icon triggers hook (all 80 Marine sponsors) ----------------------------

pub fn icons_played(
    state: &mut GameState,
    p: u8,
    icons: &[(Icon, u8)],
    before: &[u8; Icon::COUNT],
    data: &GameData,
) {
    let mut added = [0u8; Icon::COUNT];
    for &(ic, cnt) in icons {
        added[ic.idx()] = added[ic.idx()].saturating_add(cnt);
    }
    sponsors::dispatch_icon_triggers(state, p, &added, before, data);
}

// ---- Gains & map rewards ----------------------------------------------------

pub fn apply_map_rewards(state: &mut GameState, p: u8, program: &[MapReward], data: &GameData) {
    if program.is_empty() {
        return;
    }
    if uses_base_board(state, p) {
        for &reward in program {
            execute_marine_map_reward(state, p, reward, data);
        }
        return;
    }
    if collecting_marine_effects(state, p) {
        for &reward in program {
            if matches!(
                reward,
                MapReward::MaskNextActionStrength | MapReward::UnlockTournamentDiscardBoost
            ) || (state.turn.is_some()
                && matches!(
                    reward,
                    MapReward::OptionalMoveActionCard(_) | MapReward::MarkDisplayAnimal
                ))
            {
                execute_marine_map_reward(state, p, reward, data);
            } else {
                collect_marine_item(
                    state,
                    p,
                    MarineEffectItem {
                        source: MarineEffectSource::Static("map"),
                        op: MarineEffectOp::MapReward(reward),
                    },
                );
            }
        }
    } else {
        for &reward in program.iter().rev() {
            state.push(Frame::MarineMapReward { player: p, reward });
        }
    }
}

pub fn execute_marine_map_reward(state: &mut GameState, p: u8, reward: MapReward, data: &GameData) {
    match reward {
        MapReward::Gain(kind, amount) => {
            gain(
                state,
                p,
                kind,
                amount,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        MapReward::Snap => {
            mandatory_snap(state, p);
        }
        MapReward::OptionalBuild(kind, size) => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(kind, size)],
                left: 0,
            });
        }
        MapReward::OptionalChooseBuild(k0, s0, k1, s1) => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(k0, s0), (k1, s1)],
                left: 0,
            });
        }
        MapReward::OptionalMoveActionCard(rep) => {
            for _ in 0..rep {
                if !uses_base_board(state, p) && state.turn.is_some() {
                    after_finishing(state, Frame::Clever { player: p });
                } else {
                    state.push(Frame::Clever { player: p });
                }
            }
        }
        MapReward::OptionalExtraAction => {
            crate::engine::offer_extra_action(state, p, &ActionKind::ALL, None, true);
        }
        MapReward::OptionalPouch(max_c) => {
            if !state.players[p as usize].hand.is_empty() && max_c > 0 {
                state.push(Frame::AbPouch {
                    player: p,
                    left: max_c as i32,
                });
            }
        }
        MapReward::UnlockTournamentDiscardBoost => {
            state.players[p as usize].discard_boost_unlocked = true;
        }
        MapReward::MaskNextActionStrength => {
            // Strength derives dynamically from coverage, universities, and workers (`Player::action_power`).
        }
        MapReward::ReturnAssociationWorker => {
            offer_return_worker(state, p);
        }
        MapReward::StoreHandCard => {
            let pl = &state.players[p as usize];
            if pl.stored_cards.len() < 3 && !pl.hand.is_empty() {
                state.push(Frame::MapStoreCard { player: p });
            }
        }
        MapReward::Adaptation(n) => {
            adapt(state, p, n as usize);
        }
        MapReward::Hunter(n) => {
            run_hunter(state, p, n as usize, data);
        }
        MapReward::OptionalRemoveEmptyStandardEnclosure => {
            if state.players[p as usize]
                .zoo
                .buildings
                .iter()
                .any(|b| b.kind == BuildingKind::Enclosure && !b.occupied)
            {
                state.push(Frame::MarineSawing { player: p });
            }
        }
        MapReward::TakeAllDisplayAnimals => {
            for i in 0..T::DISPLAY_SIZE {
                if let Some(cid) = state.display[i] {
                    if data.card(cid).card_type == CardType::Animal {
                        let taken = take_from_display(state, i, data);
                        to_hand(state, p, taken, true);
                    }
                }
            }
        }
        MapReward::OptionalPlaySponsor { free_people } => {
            state.push(Frame::PaidSponsor {
                player: p,
                token_card: None,
                free_people,
            });
        }
        MapReward::OptionalRescueDigging => {
            state.push(Frame::MapRescueDigging { player: p, left: 1 });
        }
        MapReward::RemoveContinentAreaMarker => {
            offer_continent_reward(state, p, None, data);
        }
        MapReward::SharkAttack(n) => {
            if !crate::marine::shark_targets(state, p, data).is_empty() {
                state.push(Frame::MarineSharkAttack {
                    player: p,
                    count: n as usize,
                });
            }
        }
        MapReward::MapWave => {
            for i in 0..T::DISPLAY_SIZE {
                if state.display[i].is_some() {
                    discard_from_display(state, i, false, data);
                    break;
                }
            }
            refill_display(state, false, data);
        }
        MapReward::MarkDisplayAnimal => {
            if state.turn.is_some() {
                after_finishing(state, Frame::MarineMark { player: p });
            } else if has_markable_display_animal(state, data) {
                state.push(Frame::MarineMark { player: p });
            }
        }
        MapReward::Scavenging(n) => {
            abilities::execute_ability(
                state,
                p,
                MarineEffectSource::Static("map"),
                AnimalAbility::Scavenging(n),
                data,
            );
        }
    }
}

pub fn mandatory_snap(state: &mut GameState, p: u8) {
    if state.display.iter().any(Option::is_some) {
        state.push(Frame::AbSnap {
            player: p,
            left: 1,
            can_replenish: false,
            replenish_between: false,
            mandatory: true,
        });
    }
}

pub fn gain(
    state: &mut GameState,
    p: u8,
    kind: ResourceKind,
    amount: i32,
    source: MarineEffectSource,
    data: &GameData,
) {
    if amount <= 0 {
        return;
    }
    if collect_marine_item(
        state,
        p,
        MarineEffectItem {
            source,
            op: MarineEffectOp::Gain { kind, amount },
        },
    ) {
        return;
    }
    match kind {
        ResourceKind::Money => {
            state.players[p as usize].money += amount;
            let bonus = state
                .turn
                .as_ref()
                .and_then(|t| t.sponsors_income_bonus)
                .and_then(|(owner, b)| if owner == p { Some(b) } else { None });
            if let Some(b) = bonus {
                state.turn.as_mut().unwrap().sponsors_income_bonus = None;
                state.players[p as usize].money += b;
            }
        }
        ResourceKind::Appeal => {
            state.players[p as usize].appeal += amount;
        }
        ResourceKind::XToken => {
            let pl = &mut state.players[p as usize];
            pl.xtokens = (pl.xtokens + amount).min(T::MAX_XTOKENS);
        }
        ResourceKind::Conservation => {
            gain_conservation(state, p, amount);
        }
        ResourceKind::Reputation => {
            gain_reputation(state, p, amount, data);
        }
        ResourceKind::Worker => {
            for _ in 0..amount {
                if state.players[p as usize].workers < T::MAX_WORKERS {
                    state.players[p as usize].workers += 1;
                    let w = state.players[p as usize].workers as usize;
                    let mdef = data.map(state.map_id_for(p));
                    if let Some(ref ws) = mdef.worker_slots {
                        if w < ws.len() {
                            apply_map_rewards(state, p, &ws[w], data);
                        }
                    } else if w == T::MAX_WORKERS as usize {
                        apply_map_rewards(state, p, &mdef.last_worker, data);
                    }
                    if mdef.is_lagoon {
                        // Plan 14 (Lagoon): `marine.lagoon_find_person` searches deck (recycling discard)
                        // for any person sponsor (`board["people"]` + Promo #282 = `CardDef::is_person_sponsor`).
                        search_deck(state, p, |cid| data.card(cid).is_person_sponsor, true);
                    }
                }
            }
        }
        ResourceKind::Upgrade => {
            for _ in 0..amount {
                state.push(Frame::Upgrade { player: p });
            }
        }
        ResourceKind::Card => {
            for _ in 0..amount {
                state.push(Frame::TakeCard { player: p });
            }
        }
        ResourceKind::Clever => {
            if state.is_marine() && state.turn.is_some() {
                for _ in 0..amount {
                    after_finishing(state, Frame::Clever { player: p });
                }
            } else {
                for _ in 0..amount {
                    state.push(Frame::Clever { player: p });
                }
            }
        }
        ResourceKind::Enclosure => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::Enclosure, amount as u8)],
                left: 0,
            });
        }
        ResourceKind::Kiosk => {
            for _ in 0..amount {
                state.push(Frame::FreeBuild {
                    player: p,
                    kinds: smallvec![(BuildingKind::Kiosk, 1)],
                    left: 0,
                });
            }
        }
        ResourceKind::SpecialEnclosure => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::ReptileHouse, 5), (BuildingKind::Aviary, 5)],
                left: 0,
            });
        }
        ResourceKind::Multiplier => {
            state.push(Frame::PlaceMultiplier {
                player: p,
                actions: ActionKind::ALL.into(),
            });
        }
        ResourceKind::PartnerZoo => {
            state.push(Frame::GainPartnerZoo { player: p });
        }
        ResourceKind::University => {
            state.push(Frame::GainUniversity { player: p });
        }
        ResourceKind::SponsorForMoney => {
            state.push(Frame::PaidSponsor {
                player: p,
                token_card: None,
                free_people: false,
            });
        }
    }
}

fn gain_conservation(state: &mut GameState, p: u8, amount: i32) {
    let old = state.players[p as usize].conservation;
    let new = old + amount;
    state.players[p as usize].conservation = new;
    let crossed = |space: i32| old < space && space <= new;

    if crossed(T::CONSERVATION_FINAL_CARD_DISCARD) && !state.final_card_discarded {
        push_final_card_discards(state);
    }
    for &space in T::CONSERVATION_TILE_SPACES.iter().rev() {
        if crossed(space) {
            state.push(Frame::ConservationTile { player: p, space });
        }
    }
    if crossed(T::CONSERVATION_UPGRADE_OR_WORKER) {
        state.push(Frame::UpgradeOrWorker { player: p });
    }
}

pub fn push_final_card_discards(state: &mut GameState) {
    state.final_card_discarded = true;
    let n = state.n_players();
    for q in (0..n).rev() {
        if state.players[q].final_cards.len() > 1 {
            state.push(Frame::DiscardFinal { player: q as u8 });
        }
    }
}

pub fn gain_reputation(state: &mut GameState, p: u8, amount: i32, data: &GameData) {
    if !state.is_marine() {
        for _ in 0..amount {
            let rep = state.players[p as usize].reputation;
            if rep >= T::REPUTATION_MAX {
                state.players[p as usize].appeal += 1;
                continue;
            }
            if rep >= T::REPUTATION_CAP_WITHOUT_CARDS_II
                && !state.players[p as usize].is_upgraded(ActionKind::Cards)
            {
                break;
            }
            state.players[p as usize].reputation += 1;
            let new_rep = state.players[p as usize].reputation;
            if let Some(bonus) = T::reputation_bonus(new_rep) {
                gain(
                    state,
                    p,
                    bonus,
                    1,
                    MarineEffectSource::Static("track"),
                    data,
                );
            }
        }
        return;
    }
    for left in (0..amount).rev() {
        let rep = state.players[p as usize].reputation;
        if rep >= T::REPUTATION_CAP_WITHOUT_CARDS_II && !is_upgraded(state, p, ActionKind::Cards) {
            return;
        }
        if rep >= T::REPUTATION_MAX {
            if !state.bonus_tiles_15.is_empty() {
                if left > 0 {
                    state.push(Frame::ContinueReputation {
                        player: p,
                        remaining: left,
                    });
                }
                state.push(Frame::ConservationTile {
                    player: p,
                    space: 15,
                });
            } else {
                gain(
                    state,
                    p,
                    ResourceKind::Appeal,
                    left + 1,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
            return;
        }
        state.players[p as usize].reputation += 1;
        let new_rep = state.players[p as usize].reputation;
        let Some(bonus) = T::reputation_bonus(new_rep) else {
            continue;
        };
        let resume_idx = if left > 0 {
            state.push(Frame::ContinueReputation {
                player: p,
                remaining: left,
            });
            Some(state.stack.len() - 1)
        } else {
            None
        };
        gain(
            state,
            p,
            bonus,
            1,
            MarineEffectSource::Static("track"),
            data,
        );
        if let Some(ridx) = resume_idx {
            if state.stack.len() != ridx + 1 {
                return;
            }
            state.stack.pop();
        }
    }
}

#[inline]
pub fn uses_base_board(state: &GameState, p: u8) -> bool {
    !state.is_marine() && state.map_id_for(p).has_base_board()
}

pub fn take_map_token(state: &mut GameState, p: u8, index: usize, data: &GameData) {
    debug_assert!(state.players[p as usize].tokens[index]);
    state.players[p as usize].tokens[index] = false;
    let mdef = data.map(state.map_id_for(p));
    let prog = if uses_base_board(state, p) {
        &mdef.base_tokens[index].0
    } else {
        &mdef.tokens[index].0
    };
    apply_map_rewards(state, p, prog, data);
}

/// Break income from activated repeating left-edge tokens (`effects.py:666-676`, used in Base break phase 2).
pub fn token_income(state: &mut GameState, p: u8, data: &GameData) {
    let mdef = data.map(state.map_id_for(p));
    let toks = state.players[p as usize].tokens;
    if !uses_base_board(state, p) {
        for idx in (0..7).rev() {
            if !toks[idx] {
                apply_map_rewards(state, p, &mdef.tokens[idx].1, data);
            }
        }
        return;
    }
    for idx in 0..7 {
        if mdef.base_tokens[idx].1 && !toks[idx] {
            apply_map_rewards(state, p, &mdef.base_tokens[idx].0, data);
        }
    }
}

// ---- Partner zoos & universities --------------------------------------------

fn development_available_pz(
    state: &GameState,
    target: Continent,
    on_board: bool,
    from_supply: bool,
) -> bool {
    let used: usize = state
        .players
        .iter()
        .map(|pl| pl.partner_zoos.iter().filter(|&&c| c == target).count())
        .sum();
    let remaining = 4usize.saturating_sub(used);
    if from_supply {
        remaining > usize::from(on_board)
    } else {
        on_board && remaining > 0
    }
}

fn development_available_uni(
    state: &GameState,
    target: University,
    on_board: bool,
    from_supply: bool,
) -> bool {
    let used: usize = state
        .players
        .iter()
        .map(|pl| pl.universities.iter().filter(|&&u| u == target).count())
        .sum();
    let remaining = 4usize.saturating_sub(used);
    if from_supply {
        remaining > usize::from(on_board)
    } else {
        on_board && remaining > 0
    }
}

pub fn can_take_partner_zoo(
    state: &GameState,
    p: u8,
    continent: Continent,
    from_supply: bool,
    upgraded_override: Option<bool>,
) -> bool {
    let player = &state.players[p as usize];
    let slot = player.partner_zoos.len();
    let on_board = (state.partner_zoos_available & continent.bit()) != 0;
    if !state.is_marine() {
        return on_board
            && !player.partner_zoos.contains(&continent)
            && slot < T::MAX_PARTNER_ZOOS
            && (slot < 2 || player.is_upgraded(ActionKind::Association));
    }
    let upgraded =
        upgraded_override.unwrap_or_else(|| is_upgraded(state, p, ActionKind::Association));
    let cap = if upgraded { T::MAX_PARTNER_ZOOS } else { 2 };
    slot < cap
        && (from_supply || !player.partner_zoos.contains(&continent))
        && development_available_pz(state, continent, on_board, from_supply)
}

pub fn take_partner_zoo(
    state: &mut GameState,
    p: u8,
    continent: Continent,
    from_supply: bool,
    data: &GameData,
) {
    let slot = state.players[p as usize].partner_zoos.len();
    let before = state.players[p as usize].icons(data);
    state.players[p as usize].partner_zoos.push(continent);
    if !from_supply {
        state.partner_zoos_available &= !continent.bit();
    }
    if state.is_marine() {
        with_marine_collector(state, p, false, data, |st| {
            icons_played(st, p, &[(continent.to_icon(), 1)], &before, data);
            development_rewards(st, p, DevRewardKind::PartnerZooSlots, slot, data);
        });
    } else {
        icons_played(state, p, &[(continent.to_icon(), 1)], &before, data);
        development_rewards(state, p, DevRewardKind::PartnerZooSlots, slot, data);
    }
}

pub fn development_rewards(
    state: &mut GameState,
    p: u8,
    kind: DevRewardKind,
    slot: usize,
    data: &GameData,
) {
    let mdef = data.map(state.map_id_for(p));
    let mut program: SmallVec<[MapReward; 4]> = match kind {
        DevRewardKind::PartnerZooSlots => mdef.partner_zoo_slots[slot].iter().copied().collect(),
        DevRewardKind::UniversitySlots => mdef.university_slots[slot].iter().copied().collect(),
    };
    for pd in &mdef.paired_development {
        let bit = 1u8 << pd.ordinal;
        let pl = &mut state.players[p as usize];
        if (pl.development_claims & bit) == 0
            && pl.partner_zoos.len() >= pd.req_pz as usize
            && pl.universities.len() >= pd.req_uni as usize
        {
            pl.development_claims |= bit;
            program.extend_from_slice(&pd.effects);
        }
    }
    apply_map_rewards(state, p, &program, data);
}

pub fn can_take_university(state: &GameState, p: u8, uni: University, from_supply: bool) -> bool {
    let player = &state.players[p as usize];
    let cap = 3; // all maps have 3 university slots
    if uni.is_animal() {
        return state.is_marine()
            && (from_supply || !state.animal_university_taken)
            && player.universities.len() < cap
            && (from_supply || !player.universities.iter().any(|u| u.is_animal()))
            && !state
                .players
                .iter()
                .any(|other| other.universities.contains(&uni));
    }
    let on_board = (state.universities_available & uni.bit()) != 0;
    if !state.is_marine() {
        return on_board
            && !player.universities.contains(&uni)
            && player.universities.len() < cap;
    }
    player.universities.len() < cap
        && (from_supply || !player.universities.contains(&uni))
        && development_available_uni(state, uni, on_board, from_supply)
}

pub fn university_options(state: &GameState, p: u8, from_supply: bool) -> Vec<ActionKey> {
    let slice: &[University] = if state.is_marine() {
        &University::ALL_MARINE
    } else {
        &University::BASE
    };
    slice
        .iter()
        .copied()
        .filter(|&u| can_take_university(state, p, u, from_supply))
        .map(|uni| ActionKey::University {
            uni,
            extra_workers: 0,
        })
        .collect()
}

pub fn take_university(
    state: &mut GameState,
    p: u8,
    uni: University,
    from_supply: bool,
    data: &GameData,
) {
    let slot = state.players[p as usize].universities.len();
    let before = state.players[p as usize].icons(data);
    state.players[p as usize].universities.push(uni);
    if uni.is_animal() {
        if !from_supply {
            state.animal_university_taken = true;
        }
        let icon = uni.animal_icon().unwrap();
        with_marine_collector(state, p, false, data, |st| {
            icons_played(st, p, &[(Icon::Science, 1), (icon, 1)], &before, data);
            development_rewards(st, p, DevRewardKind::UniversitySlots, slot, data);
            collect_marine_item(
                st,
                p,
                MarineEffectItem {
                    source: MarineEffectSource::Static(uni.as_str()),
                    op: MarineEffectOp::UniversitySearch(icon),
                },
            );
        });
        return;
    }
    if !from_supply {
        state.universities_available &= !uni.bit();
    }
    let science = match uni {
        University::Science2 => 2,
        University::ScienceRep => 1,
        _ => 0,
    };
    let rep = match uni {
        University::Hand => 1,
        University::ScienceRep => 2,
        _ => 0,
    };
    if state.is_marine() {
        with_marine_collector(state, p, false, data, |st| {
            if science > 0 {
                icons_played(st, p, &[(Icon::Science, science)], &before, data);
            }
            development_rewards(st, p, DevRewardKind::UniversitySlots, slot, data);
            if rep > 0 {
                collect_marine_item(
                    st,
                    p,
                    MarineEffectItem {
                        source: MarineEffectSource::Static(uni.as_str()),
                        op: MarineEffectOp::Gain {
                            kind: ResourceKind::Reputation,
                            amount: rep,
                        },
                    },
                );
            }
        });
        return;
    }
    if science > 0 {
        icons_played(state, p, &[(Icon::Science, science)], &before, data);
    }
    let mdef = data.map(state.map_id_for(p));
    let mut program: SmallVec<[MapReward; 4]> = mdef.university_slots[slot].iter().copied().collect();
    for pd in &mdef.paired_development {
        let bit = 1u8 << pd.ordinal;
        let pl = &mut state.players[p as usize];
        if (pl.development_claims & bit) == 0
            && pl.partner_zoos.len() >= pd.req_pz as usize
            && pl.universities.len() >= pd.req_uni as usize
        {
            pl.development_claims |= bit;
            program.extend_from_slice(&pd.effects);
        }
    }
    if rep > 0 && !program.is_empty() {
        let mut items: Vec<MarineEffectItem> = Vec::with_capacity(program.len() + 1);
        for &reward in &program {
            if matches!(
                reward,
                MapReward::MaskNextActionStrength | MapReward::UnlockTournamentDiscardBoost
            ) || (state.turn.is_some()
                && matches!(
                    reward,
                    MapReward::OptionalMoveActionCard(_) | MapReward::MarkDisplayAnimal
                ))
            {
                execute_marine_map_reward(state, p, reward, data);
            } else {
                items.push(MarineEffectItem {
                    source: MarineEffectSource::Static("map"),
                    op: MarineEffectOp::MapReward(reward),
                });
            }
        }
        items.push(MarineEffectItem {
            source: MarineEffectSource::Static(uni.as_str()),
            op: MarineEffectOp::Gain {
                kind: ResourceKind::Reputation,
                amount: rep,
            },
        });
        queue_marine_effects(state, p, items, false, data);
        return;
    }
    apply_map_rewards(state, p, &program, data);
    if rep > 0 {
        gain(
            state,
            p,
            ResourceKind::Reputation,
            rep,
            MarineEffectSource::Static("gain"),
            data,
        );
    }
}

// ---- Buildings & coverage rewards -------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn place_building(
    state: &mut GameState,
    p: u8,
    kind: BuildingKind,
    size: u8,
    cells_mask: u64,
    name: Option<CardId>,
    bonus_repeats: usize,
    data: &GameData,
) -> BldgId {
    let before_aq = if state.is_marine() && kind.is_aquarium() {
        Some(state.players[p as usize].icons(data))
    } else {
        None
    };
    let mid = state.map_id_for(p);
    let (bid, bonuses) = state.players[p as usize].zoo.place(
        data.map(mid),
        kind,
        size,
        cells_mask,
        name.unwrap_or(CardId::NONE),
    );

    if !state.is_marine() {
        let h_mask = data.map(mid).hollywood_mask;
        if h_mask != 0 {
            let cnt = (cells_mask & h_mask).count_ones();
            for _ in 0..cnt {
                reveal_until_sponsor(state, p, data);
            }
        }
    }
    apply_outdoor_area(state, p, bid, data);
    if uses_base_board(state, p) && state.players[p as usize].has_card(data.special.c221) {
        let mdef = data.map(mid);
        let mut m = cells_mask & mdef.bits.border_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if mdef.cells[idx].bonus.is_some() {
                state.push(Frame::Archaeologist { player: p });
            }
        }
    }
    relocate::after_special_built(state, p, bid, data);

    with_marine_collector(state, p, false, data, |st| {
        if let Some(before) = before_aq {
            icons_played(st, p, &[(Icon::Water, 1)], &before, data);
        }
        sponsors::terrain_build_hook(st, p, cells_mask, data);
        if kind == BuildingKind::Pavilion {
            gain(
                st,
                p,
                ResourceKind::Appeal,
                1,
                MarineEffectSource::Static("build"),
                data,
            );
            if st.is_marine() && st.players[p as usize].has_card(data.special.c276) {
                let bit = 1u8 << p;
                let already = match st.turn.as_ref() {
                    Some(t) => (t.pavilion_x_paid & bit) != 0,
                    None => (st.turn_flags.break_pavilion_x_paid & bit) != 0,
                };
                if !already {
                    match st.turn.as_mut() {
                        Some(t) => t.pavilion_x_paid |= bit,
                        None => st.turn_flags.break_pavilion_x_paid |= bit,
                    }
                    gain(
                        st,
                        p,
                        ResourceKind::XToken,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                }
            }
        }
        coverage_rewards(st, p, &bonuses, bonus_repeats, cells_mask, true, data);
    });
    bid
}

pub fn coverage_rewards(
    state: &mut GameState,
    p: u8,
    bonuses: &[PlacementBonus],
    bonus_repeats: usize,
    added_cells_mask: u64,
    physical_coverage: bool,
    data: &GameData,
) {
    with_marine_collector(state, p, false, data, |st| {
        let mdef = data.map(st.map_id_for(p));
        if !mdef.regions.is_empty() && added_cells_mask != 0 {
            let occ = st.players[p as usize].zoo.occ_mask;
            for region in mdef.regions.iter().rev() {
                if (region.cells_mask & added_cells_mask) != 0
                    && (occ & region.cells_mask) == region.cells_mask
                {
                    apply_map_rewards(st, p, &region.immediate, data);
                }
            }
        }
        if !st.players[p as usize].full_cover_scored
            && st.players[p as usize].zoo.is_fully_covered(&mdef.bits)
        {
            st.players[p as usize].full_cover_scored = true;
            if let Some(ref fc) = mdef.full_coverage {
                apply_map_rewards(st, p, fc, data);
            } else {
                gain(
                    st,
                    p,
                    ResourceKind::Appeal,
                    T::FULL_COVER_APPEAL,
                    MarineEffectSource::Static("build"),
                    data,
                );
            }
        }
        if st.is_marine() && physical_coverage && added_cells_mask != 0 {
            let h_mask = data.map(st.map_id_for(p)).hollywood_mask;
            if h_mask != 0 {
                let mut hm = added_cells_mask & h_mask;
                while hm != 0 {
                    hm &= hm - 1;
                    if !collect_marine_item(
                        st,
                        p,
                        MarineEffectItem {
                            source: MarineEffectSource::Static("hollywood_hills"),
                            op: MarineEffectOp::RevealSponsor,
                        },
                    ) {
                        reveal_until_sponsor(st, p, data);
                    }
                }
            }
        }
        if st.is_marine() && st.players[p as usize].has_card(data.special.c280) {
            return;
        }
        if !uses_base_board(st, p) && physical_coverage && st.players[p as usize].has_card(data.special.c221) {
            // Archaeologist (#221): border bonus cell covered -> queue uncovered bonus copy
            let mut m = added_cells_mask & data.map(st.map_id_for(p)).bits.border_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if data.map(st.map_id_for(p)).cells[idx].bonus.is_some()
                    && !collect_marine_item(
                        st,
                        p,
                        MarineEffectItem {
                            source: MarineEffectSource::Card(data.special.c221),
                            op: MarineEffectOp::Archaeologist,
                        },
                    )
                {
                    st.push(Frame::Archaeologist { player: p });
                }
            }
        }
        for &bonus in bonuses.iter().rev() {
            let reward = [crate::data::Map0Def::placement_reward(bonus)];
            for _ in 0..bonus_repeats {
                apply_map_rewards(st, p, &reward, data);
            }
        }
    });
}

// ---- Track tiles & shared choice frames -------------------------------------

pub fn apply_marine_track_tile(state: &mut GameState, p: u8, tile: BonusTile, data: &GameData) {
    state.players[p as usize].claim_track_tile(tile);
    if tile.is_held() {
        return;
    }
    if tile == BonusTile::SnapAndHandLimit1 {
        mandatory_snap(state, p);
        return;
    }
    state.players[p as usize].mark_track_tile_used(tile);
    match tile {
        BonusTile::Posturing3 => {
            abilities::execute_ability(
                state,
                p,
                MarineEffectSource::Static("posturing_3"),
                AnimalAbility::Posturing(3),
                data,
            );
        }
        BonusTile::Adaptation3 => {
            adapt(state, p, 3);
        }
        BonusTile::Cards3 => {
            for _ in 0..3 {
                state.push(Frame::MarineTakeInRange { player: p });
            }
        }
        BonusTile::Money10 => {
            gain(
                state,
                p,
                ResourceKind::Money,
                10,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::Xtoken3 => {
            gain(
                state,
                p,
                ResourceKind::XToken,
                3,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::Reputation2 => {
            gain(
                state,
                p,
                ResourceKind::Reputation,
                2,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::University => {
            gain(
                state,
                p,
                ResourceKind::University,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::PartnerZoo => {
            gain(
                state,
                p,
                ResourceKind::PartnerZoo,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::Enclosure3 => {
            gain(
                state,
                p,
                ResourceKind::Enclosure,
                3,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        BonusTile::Multiplier => {
            gain(
                state,
                p,
                ResourceKind::Multiplier,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        _ => unreachable!(),
    }
}

pub fn free_build_options(
    state: &GameState,
    p: u8,
    kinds: &[(BuildingKind, u8)],
    data: &GameData,
) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let build2 = player.is_upgraded(ActionKind::Build);
    let any_terrain = player.has_card(data.special.c219);
    let mut out = Vec::new();
    for &(kind, size) in kinds {
        let spots = player.zoo.legal_placements(
            data.map(player.zoo.map_id),
            kind,
            size,
            build2,
            0,
            0,
            0,
            true,
            any_terrain,
            false,
        );
        for mask in spots {
            out.push(ActionKey::Build {
                verb: BuildVerb::Place,
                kind,
                size,
                cells: mask,
            });
        }
    }
    out.push(ActionKey::Skip);
    out
}

pub fn offer_return_worker(state: &mut GameState, p: u8) {
    if state.players[p as usize].workers_out.iter().any(|&n| n > 0) {
        state.push(Frame::MarineReturnWorker { player: p });
    }
}

pub fn adapt(state: &mut GameState, p: u8, count: usize) {
    let mut drawn: SmallVec<[CardId; 4]> = SmallVec::new();
    for _ in 0..count {
        if state.final_deck.is_empty() {
            std::mem::swap(&mut state.final_deck, &mut state.final_discard);
            state.rng.shuffle(&mut state.final_deck);
            crate::public_events::mark_hidden_reveal(state);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::FinalDeckReshuffled
            });
        }
        if let Some(c) = state.final_deck.pop() {
            crate::public_events::mark_hidden_reveal(state);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::FinalDeckPopped
            });
            drawn.push(c);
        }
    }
    if !drawn.is_empty() {
        let n = drawn.len();
        state.players[p as usize]
            .final_cards
            .extend_from_slice(&drawn);
        state.push(Frame::MarineAdapt {
            player: p,
            count: n,
        });
    }
}

pub fn search_deck<F: Fn(CardId) -> bool>(
    state: &mut GameState,
    p: u8,
    matches: F,
    recycle: bool,
) -> Option<CardId> {
    let mut misses: Vec<CardId> = Vec::new();
    let mut found = None;
    let limit = state.deck.len() + if recycle { state.discard.len() } else { 0 };
    for _ in 0..limit {
        let Some(card) = draw_from_deck(state) else {
            break;
        };
        if matches(card) {
            found = Some(card);
            to_hand(state, p, card, true);
            break;
        }
        misses.push(card);
    }
    if !misses.is_empty() {
        let above_count = state.deck.len();
        misses.reverse();
        crate::public_events::mark_hidden_reveal(state);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::SearchDeckMisses {
                misses_bottom_to_top: misses.clone(),
                above_count,
            }
        });
        misses.append(&mut state.deck);
        state.deck = misses;
    }
    found
}

pub fn search_icon(state: &mut GameState, p: u8, icon: Icon, recycle: bool, data: &GameData) {
    search_deck(
        state,
        p,
        |cid| {
            let c = data.card(cid);
            matches!(c.card_type, CardType::Animal | CardType::Sponsor) && c.tags.contains(&icon)
        },
        recycle,
    );
}

pub fn run_hunter(state: &mut GameState, p: u8, value: usize, data: &GameData) {
    let mut revealed = Vec::with_capacity(value);
    for _ in 0..value {
        if let Some(c) = draw_from_deck(state) {
            revealed.push(c);
        }
    }
    if revealed
        .iter()
        .any(|&c| data.card(c).card_type == CardType::Animal)
    {
        state.push(Frame::AbHunter {
            player: p,
            cards: revealed,
        });
    } else {
        state.discard.extend_from_slice(&revealed);
    }
}

pub fn has_markable_display_animal(state: &GameState, data: &GameData) -> bool {
    state.display.iter().flatten().any(|&cid| {
        state.display_mark_of(cid).is_none() && data.card(cid).card_type == CardType::Animal
    })
}

// ---- Project reward execution (`marine.py:548-630`) -------------------------

pub fn project_reward_options(
    state: &GameState,
    p: u8,
    program: &[ProjectProgramItem],
    token: Option<usize>,
    data: &GameData,
) -> Vec<ActionKey> {
    if state.merge_effect_choices {
        let token_gains: Option<SmallVec<[(ResourceKind, i32); 2]>> = match token {
            Some(tok) => {
                let mut g = SmallVec::new();
                let mut ok = true;
                for &r in &data.map(state.map_id_for(p)).tokens[tok].0 {
                    if let Some(pg) = r.pure_gain() {
                        g.push(pg);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    Some(g)
                } else {
                    None
                }
            }
            None => Some(SmallVec::new()),
        };
        if let Some(mut gains) = token_gains {
            let mut all_const = true;
            for item in program {
                match item {
                    ProjectProgramItem::Gain { resource, amount }
                    | ProjectProgramItem::Effect(ProjectEffectSpec::GainConst {
                        resource,
                        amount,
                    }) => gains.push((*resource, *amount)),
                    _ => {
                        all_const = false;
                        break;
                    }
                }
            }
            if all_const && equivalent_gains(state, p, &gains, data) {
                return vec![ActionKey::Done];
            }
        }
    }
    if token.is_some() && program.len() == 1 {
        vec![ActionKey::ProjectOrderProject, ActionKey::ProjectOrderCube]
    } else if token.is_some() && program.len() > 1 {
        let mut out = Vec::with_capacity(1 + program.len());
        out.push(ActionKey::ProjectOrderCube);
        for idx in 0..program.len() {
            out.push(ActionKey::ProjectOrderIdx(idx));
        }
        out
    } else if token.is_some() {
        vec![ActionKey::ProjectOrderCube]
    } else {
        (0..program.len()).map(ActionKey::ProjectOrderIdx).collect()
    }
}

pub fn project_reward_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().expect("MarineProjectRewardOrder");
    let Frame::MarineProjectRewardOrder {
        player,
        source,
        program,
        token,
    } = frame
    else {
        unreachable!()
    };
    match *option {
        ActionKey::Done => {
            if let Some(tok) = token {
                state.push(Frame::MarineProjectCube { player, token: tok });
            }
            state.push(Frame::MarineProjectRewards {
                player,
                source,
                program,
            });
        }
        ActionKey::ProjectOrderCube => {
            if program.len() == 1 {
                state.push(Frame::MarineProjectRewards {
                    player,
                    source,
                    program,
                });
            } else if !program.is_empty() {
                state.push(Frame::MarineProjectRewardOrder {
                    player,
                    source,
                    program,
                    token: None,
                });
            }
            take_map_token(state, player, token.expect("token on cube"), data);
        }
        ActionKey::ProjectOrderProject => {
            state.push(Frame::MarineProjectCube {
                player,
                token: token.expect("token on project"),
            });
            if program.len() == 1 {
                state.push(Frame::MarineProjectRewards {
                    player,
                    source,
                    program,
                });
            } else {
                state.push(Frame::MarineProjectRewardOrder {
                    player,
                    source,
                    program,
                    token: None,
                });
            }
        }
        ActionKey::ProjectOrderIdx(idx) => {
            let mut rem = program;
            let chosen = rem.remove(idx);
            if rem.len() == 1 && token.is_none() {
                let last = rem.pop().unwrap();
                state.push(Frame::MarineProjectEffect {
                    player,
                    source,
                    item: last,
                });
            } else if !rem.is_empty() {
                state.push(Frame::MarineProjectRewardOrder {
                    player,
                    source,
                    program: rem,
                    token,
                });
            } else if let Some(tok) = token {
                state.push(Frame::MarineProjectCube { player, token: tok });
            }
            state.push(Frame::MarineProjectEffect {
                player,
                source,
                item: chosen,
            });
        }
        _ => panic!("illegal option {option:?} for MarineProjectRewardOrder"),
    }
}

pub fn run_project_effect(
    state: &mut GameState,
    p: u8,
    source: CardId,
    item: ProjectProgramItem,
    data: &GameData,
) {
    match item {
        ProjectProgramItem::Gain { resource, amount } => {
            gain(
                state,
                p,
                resource,
                amount,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ProjectProgramItem::Effect(spec) => match spec {
            ProjectEffectSpec::GainConst { resource, amount } => {
                gain(
                    state,
                    p,
                    resource,
                    amount,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
            ProjectEffectSpec::GainFloorDiv {
                resource,
                metric,
                divisor,
            } => {
                let amount = scoring::metric(state, p as usize, &metric, data) / divisor;
                gain(
                    state,
                    p,
                    resource,
                    amount,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
            ProjectEffectSpec::RevealUntilIcon(icon) => {
                search_icon(state, p, icon, true, data);
            }
            ProjectEffectSpec::TriggerReefDwellers => {
                state.push(Frame::MarineReefGroup { player: p });
            }
            ProjectEffectSpec::Posturing(amt) => {
                abilities::execute_ability(
                    state,
                    p,
                    MarineEffectSource::Card(source),
                    AnimalAbility::Posturing(amt),
                    data,
                );
            }
            ProjectEffectSpec::SunBathing(amt) => {
                abilities::execute_ability(
                    state,
                    p,
                    MarineEffectSource::Card(source),
                    AnimalAbility::SunBathing(amt),
                    data,
                );
            }
            ProjectEffectSpec::Digging(amt) => {
                abilities::execute_ability(
                    state,
                    p,
                    MarineEffectSource::Card(source),
                    AnimalAbility::Digging(amt),
                    data,
                );
            }
            ProjectEffectSpec::HunterMetric(metric) => {
                let amt = scoring::metric(state, p as usize, &metric, data);
                abilities::execute_ability(
                    state,
                    p,
                    MarineEffectSource::Card(source),
                    AnimalAbility::Hunter(amt as u8),
                    data,
                );
            }
            ProjectEffectSpec::Clever => {
                abilities::execute_ability(
                    state,
                    p,
                    MarineEffectSource::Card(source),
                    AnimalAbility::Clever,
                    data,
                );
            }
        },
    }
}

// ---- Break income ordering (`map_rules.py:236-376`) -------------------------

/// Whether sponsor `cid` has break income in Marine Worlds (all 80 Marine sponsors + Promo #281).
pub fn sponsor_has_break_income(cid: CardId, data: &GameData) -> bool {
    sponsors::has_break_income(data.card(cid).card_num)
}

pub fn push_arcade_break_order(state: &mut GameState, p: u8, data: &GameData) -> bool {
    let player = &state.players[p as usize];
    if !player.has_card(data.special.c281) {
        return false;
    }
    let mut items = vec![
        BreakIncomeItem::Appeal,
        BreakIncomeItem::Kiosk,
        BreakIncomeItem::Map,
    ];
    for r in &data.map(player.zoo.map_id).regions {
        if !r.income.is_empty() {
            items.push(BreakIncomeItem::Region(r.id));
        }
    }
    let use_base_b = uses_base_board(state, p);
    let mdef = data.map(player.zoo.map_id);
    for (idx, &has_token) in player.tokens.iter().enumerate() {
        let has_inc = if use_base_b {
            mdef.base_tokens[idx].1
        } else {
            !mdef.tokens[idx].1.is_empty()
        };
        if !has_token && has_inc {
            items.push(BreakIncomeItem::Token(idx as u8));
        }
    }
    for &cid in &player.zoo_cards {
        let num = data.card(cid).card_num;
        let has_inc = if state.is_marine() {
            sponsors::has_break_income(num)
        } else {
            sponsors::has_break_income(num) && !matches!(num, 265 | 274)
        };
        if has_inc {
            items.push(BreakIncomeItem::Sponsor(cid));
        }
    }
    state.push(Frame::TokenBreakOrder { player: p, items });
    true
}

pub fn push_marine_break_order_if_needed(state: &mut GameState, p: u8, data: &GameData) -> bool {
    if !state.is_marine() {
        return false;
    }
    let player = &state.players[p as usize];
    let mut token_items = Vec::new();
    let map_def = data.map(player.zoo.map_id);
    for idx in 0..7 {
        let inc = &map_def.tokens[idx].1;
        if !player.tokens[idx] && !inc.is_empty() {
            let repeats = if inc.len() == 1 {
                match inc[0] {
                    MapReward::OptionalMoveActionCard(r) if r > 1 => r,
                    _ => 1,
                }
            } else {
                1
            };
            if repeats > 1 {
                for _ in 0..repeats {
                    token_items.push(BreakIncomeItem::TokenOnce(idx as u8));
                }
            } else {
                token_items.push(BreakIncomeItem::Token(idx as u8));
            }
        }
    }
    let mut sponsor_items = Vec::new();
    for &cid in &player.zoo_cards {
        if sponsor_has_break_income(cid, data) {
            sponsor_items.push(BreakIncomeItem::Sponsor(cid));
        }
    }
    let region_items: Vec<BreakIncomeItem> = map_def
        .regions
        .iter()
        .map(|r| BreakIncomeItem::Region(r.id))
        .collect();
    if region_items.is_empty() && token_items.is_empty() && sponsor_items.is_empty() {
        return false;
    }
    let mut items = vec![
        BreakIncomeItem::Appeal,
        BreakIncomeItem::Kiosk,
        BreakIncomeItem::Map,
    ];
    items.extend(region_items);
    items.extend(token_items);
    items.extend(sponsor_items);
    state.push(Frame::TokenBreakOrder { player: p, items });
    true
}

pub fn break_order_options(
    state: &GameState,
    p: u8,
    items: &[BreakIncomeItem],
    data: &GameData,
) -> Vec<ActionKey> {
    if state.merge_effect_choices && items.len() > 1 {
        let player = &state.players[p as usize];
        let mut gains: SmallVec<[(ResourceKind, i32); 8]> = SmallVec::new();
        let mut has_appeal_track = false;
        let mut appeal_delta = 0i32;
        let mut all_ok = true;
        for &item in items {
            match item {
                BreakIncomeItem::Appeal => {
                    has_appeal_track = true;
                    gains.push((ResourceKind::Money, T::appeal_income(player.appeal)));
                }
                BreakIncomeItem::Kiosk => {
                    gains.push((
                        ResourceKind::Money,
                        player.zoo.kiosk_income(&data.map(player.zoo.map_id).bits),
                    ));
                }
                BreakIncomeItem::Map => {
                    gains.push((ResourceKind::Money, flat_map_income_amount(state, p, data)));
                }
                BreakIncomeItem::Region(rid) => {
                    let mdef = data.map(player.zoo.map_id);
                    if let Some(reg) = mdef.regions.iter().find(|r| r.id == rid) {
                        if (player.zoo.occ_mask & reg.cells_mask) == reg.cells_mask {
                            for &r in &reg.income {
                                if let Some((rk, amt)) = r.pure_gain() {
                                    gains.push((rk, amt));
                                    if rk == ResourceKind::Appeal {
                                        appeal_delta += amt;
                                    }
                                } else {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if !all_ok {
                                break;
                            }
                        }
                    }
                }
                BreakIncomeItem::Token(idx) | BreakIncomeItem::TokenOnce(idx) => {
                    let mdef = data.map(player.zoo.map_id);
                    let prog = if uses_base_board(state, p) {
                        &mdef.base_tokens[idx as usize].0
                    } else {
                        &mdef.tokens[idx as usize].1
                    };
                    for &r in prog {
                        if let Some((rk, amt)) = r.pure_gain() {
                            gains.push((rk, amt));
                            if rk == ResourceKind::Appeal {
                                appeal_delta += amt;
                            }
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if !all_ok {
                        break;
                    }
                }
                BreakIncomeItem::Sponsor(_) => {
                    all_ok = false;
                    break;
                }
            }
        }
        if all_ok
            && !(has_appeal_track
                && T::appeal_income(player.appeal + appeal_delta)
                    != T::appeal_income(player.appeal))
            && equivalent_gains(state, p, &gains, data)
        {
            return vec![ActionKey::Done];
        }
    }
    items
        .iter()
        .enumerate()
        .map(|(idx, &item)| ActionKey::BreakToken { item, idx })
        .collect()
}

pub fn break_order_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().expect("TokenBreakOrder");
    let Frame::TokenBreakOrder { player, mut items } = frame else {
        unreachable!()
    };
    if matches!(option, ActionKey::Done) {
        for item in items.into_iter().rev() {
            state.push(Frame::BreakIncomeEntry { player, item });
        }
        return;
    }
    let ActionKey::BreakToken { idx, .. } = *option else {
        panic!("bad option {option:?} for TokenBreakOrder");
    };
    let chosen = items.remove(idx);
    if !items.is_empty() {
        state.push(Frame::TokenBreakOrder { player, items });
    }
    run_break_income_entry(state, player, chosen, data);
}

pub fn run_break_income_entry(
    state: &mut GameState,
    p: u8,
    item: BreakIncomeItem,
    data: &GameData,
) {
    match item {
        BreakIncomeItem::Appeal => {
            let amt = T::appeal_income(state.players[p as usize].appeal);
            gain(
                state,
                p,
                ResourceKind::Money,
                amt,
                MarineEffectSource::Static("income"),
                data,
            );
        }
        BreakIncomeItem::Kiosk => {
            let amt = state.players[p as usize]
                .zoo
                .kiosk_income(&data.map(state.map_id_for(p)).bits);
            gain(
                state,
                p,
                ResourceKind::Money,
                amt,
                MarineEffectSource::Static("income"),
                data,
            );
        }
        BreakIncomeItem::Map => {
            let amt = flat_map_income_amount(state, p, data);
            if amt > 0 {
                gain(
                    state,
                    p,
                    ResourceKind::Money,
                    amt,
                    MarineEffectSource::Static("income"),
                    data,
                );
            }
        }
        BreakIncomeItem::Region(region) => {
            state.push(Frame::MapRegionIncome { player: p, region });
        }
        BreakIncomeItem::Token(idx) => {
            let mdef = data.map(state.map_id_for(p));
            let prog = if uses_base_board(state, p) {
                &mdef.base_tokens[idx as usize].0
            } else {
                &mdef.tokens[idx as usize].1
            };
            apply_map_rewards(state, p, prog, data);
        }
        BreakIncomeItem::TokenOnce(idx) => {
            let prog = &data.map(state.map_id_for(p)).tokens[idx as usize].1;
            if let Some(&first) = prog.first() {
                let single = match first {
                    MapReward::OptionalMoveActionCard(_) => MapReward::OptionalMoveActionCard(1),
                    other => other,
                };
                apply_map_rewards(state, p, &[single], data);
            }
        }
        BreakIncomeItem::Sponsor(cid) => {
            sponsors::run_income(state, p, cid, data);
        }
    }
}

#[cfg(test)]
mod issue3_base_university_tests {
    use super::*;
    use crate::data::game_data;
    use crate::engine;
    use crate::ids::{MapId, Ruleset};
    use crate::state::GameConfig;

    fn run_uni_order_case(
        ruleset: Ruleset,
        map_id: MapId,
        uni: University,
        upgrade_first: bool,
    ) -> i32 {
        let data = game_data();
        let cfg = GameConfig {
            n_players: 2,
            ruleset,
            marine_draft: ruleset == Ruleset::Marine,
            peaceful: false,
            seat_maps: smallvec![map_id, map_id],
            promo_packs: if ruleset == Ruleset::Marine { 0b11 } else { 0 },
            merge_effect_choices: false,
        };
        let mut st = engine::new_game_with_config(7, &cfg, data, false);
        st.stack.clear();
        st.push(Frame::Turn { player: 0 });
        st.players[0].reputation = 9;
        assert!(!is_upgraded(&st, 0, ActionKind::Cards));
        if map_id == MapId::Plant1 {
            st.players[0].partner_zoos.push(Continent::Africa);
        } else {
            st.players[0].universities.push(University::Science2);
        }
        take_university(&mut st, 0, uni, false, data);
        engine::settle(&mut st, data);

        let opts = engine::legal_options(&st, data);
        assert_eq!(
            opts.len(),
            2,
            "expected 2 order choices on ({ruleset:?}, {map_id:?}), got {opts:?}"
        );
        assert_eq!(opts[0], ActionKey::Reef { source: None, idx: 0 });
        assert_eq!(opts[1], ActionKey::Reef { source: None, idx: 1 });

        let first_pick = if upgrade_first { opts[0].clone() } else { opts[1].clone() };
        engine::step(&mut st, &first_pick, data).unwrap();

        for _ in 0..8 {
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let cur_opts = engine::legal_options(&st, data);
            if let Some(upg) = cur_opts
                .iter()
                .find(|k| matches!(k, ActionKey::Upgrade(ActionKind::Cards)))
                .cloned()
            {
                engine::step(&mut st, &upg, data).unwrap();
            } else {
                engine::step(&mut st, &cur_opts[0].clone(), data).unwrap();
            }
        }
        assert!(is_upgraded(&st, 0, ActionKind::Cards));
        st.players[0].reputation
    }

    #[test]
    fn base_university_rep_can_follow_map_upgrade_marine_and_base() {
        for ruleset in [Ruleset::Marine, Ruleset::Base] {
            for map_id in [MapId::Map0, MapId::Plan7, MapId::Plan13, MapId::Plant1] {
                assert_eq!(run_uni_order_case(ruleset, map_id, University::Hand, true), 10);
                assert_eq!(run_uni_order_case(ruleset, map_id, University::Hand, false), 9);
                assert_eq!(
                    run_uni_order_case(ruleset, map_id, University::ScienceRep, true),
                    11
                );
                assert_eq!(
                    run_uni_order_case(ruleset, map_id, University::ScienceRep, false),
                    9
                );
            }
        }
    }

    #[test]
    fn first_base_university_on_empty_slot_adds_no_extra_order_frame() {
        let data = game_data();
        let mut st = engine::new_game_with_map(7, MapId::Map0, data, false);
        st.stack.clear();
        st.push(Frame::Turn { player: 0 });
        st.players[0].reputation = 5;
        take_university(&mut st, 0, University::Hand, false, data);
        engine::settle(&mut st, data);
        assert!(
            matches!(st.stack.last(), Some(Frame::Turn { .. })) && st.stack.len() == 1,
            "expected no extra choice frame on empty slot 0, got {:?}",
            st.stack
        );
        assert_eq!(st.players[0].reputation, 6);
    }

    #[test]
    fn reptile_house_capacity_is_5_not_7_and_promo_282_flat_threshold() {
        let data = game_data();
        let mut st = engine::new_game_with_map(7, MapId::Map0, data, false);
        let mdef = data.map(MapId::Map0);
        let rh_mask = mdef.std_shapes[8][0].mask;
        let (bid, _) = st.players[0]
            .zoo
            .place(mdef, BuildingKind::ReptileHouse, 5, rh_mask, CardId::NONE);
        let rep_card = data
            .cards
            .iter()
            .find(|c| {
                c.card_type == CardType::Animal
                    && c.enc_water == 0
                    && c.enc_rock == 0
                    && c.accommodations.iter().any(|a| {
                        a.kind == crate::data::AccommodationKind::ReptileHouse && a.capacity == 1
                    })
            })
            .expect("size-1 reptile card");
        st.players[0].zoo.buildings[bid as usize].used = 4;
        assert!(crate::actions::animals::housings(&st.players[0], rep_card, data)
            .iter()
            .any(|&(b, _)| b == bid));
        st.players[0].zoo.buildings[bid as usize].used = 5;
        assert!(!crate::actions::animals::housings(&st.players[0], rep_card, data)
            .iter()
            .any(|&(b, _)| b == bid));

        // Promo #282: flat 1 CP at >=5 person sponsors (not 2 CP at 10)
        let c282 = data.special.c282;
        let others: Vec<CardId> = data
            .cards
            .iter()
            .enumerate()
            .filter(|&(i, c)| c.is_person_sponsor && CardId(i as u16) != c282)
            .map(|(i, _)| CardId(i as u16))
            .collect();
        for (extra_count, want_cp) in [(3usize, 0i32), (4, 1), (9, 1)] {
            let mut s2 = engine::new_game_with_map(7, MapId::Map0, data, false);
            s2.players[0].zoo_cards.clear();
            s2.players[0].conservation = 0;
            s2.players[0].zoo_cards.push(c282);
            s2.players[0]
                .zoo_cards
                .extend_from_slice(&others[..extra_count]);
            scoring::score_promo_endgame(&mut s2, data);
            assert_eq!(s2.players[0].conservation, want_cp);
        }
    }

    #[test]
    fn base_rules_fixes_sponsors_tokens_and_upgrade_cap() {
        let data = game_data();
        let cfg = GameConfig {
            n_players: 2,
            ruleset: Ruleset::Base,
            marine_draft: false,
            peaceful: false,
            seat_maps: smallvec![MapId::Map0, MapId::Plan3],
            promo_packs: 0,
            merge_effect_choices: false,
        };
        let mut st = engine::new_game_with_config(7, &cfg, data, false);
        st.stack.clear();
        st.push(Frame::Turn { player: 0 });
        // Base Map0 token 0 = Snap; Plan3 token 3 = OptionalExtraAction; Plan7 token 3 = OptionalPouch(2)
        assert_eq!(data.map(MapId::Map0).base_tokens[0].0.as_slice(), &[MapReward::Snap]);
        assert_eq!(
            data.map(MapId::Plan3).base_tokens[3].0.as_slice(),
            &[MapReward::OptionalExtraAction]
        );
        assert_eq!(
            data.map(MapId::Plan7).base_tokens[3].0.as_slice(),
            &[MapReward::OptionalPouch(2)]
        );
        // Base 4-upgrade cap on Map0 (upgrading 4 cards leaves only Skip on 5th upgrade)
        for &k in &[
            ActionKind::Animals,
            ActionKind::Build,
            ActionKind::Cards,
            ActionKind::Sponsors,
        ] {
            st.push(Frame::Upgrade { player: 0 });
            engine::step(&mut st, &ActionKey::Upgrade(k), data).unwrap();
        }
        st.push(Frame::Upgrade { player: 0 });
        assert_eq!(engine::legal_options(&st, data), vec![ActionKey::Skip]);
        st.stack.pop();

        // Base #229 Expert in Small Animals immediate: +1 appeal per small animal in zoo
        let small_animal = data
            .cards
            .iter()
            .enumerate()
            .find(|(_, c)| c.card_type == CardType::Animal && c.is_small)
            .map(|(i, _)| CardId(i as u16))
            .expect("small animal card");
        st.players[0].zoo_cards.push(small_animal);
        let a0 = st.players[0].appeal;
        crate::sponsors::run_base_immediate(&mut st, 0, data.special.c229, data);
        assert_eq!(st.players[0].appeal, a0 + 1);

        // Search icon recycles discard
        let bird_id = data
            .cards
            .iter()
            .enumerate()
            .find(|(_, c)| c.card_type == CardType::Animal && c.tags.contains(&Icon::Bird))
            .map(|(i, _)| CardId(i as u16))
            .expect("bird card");
        st.deck.clear();
        st.discard.clear();
        st.discard.push(bird_id);
        st.players[0].hand.clear();
        search_icon(&mut st, 0, Icon::Bird, true, data);
        assert!(st.players[0].hand.contains(&bird_id));
    }
}
