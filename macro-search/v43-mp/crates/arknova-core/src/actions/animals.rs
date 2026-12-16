//! Animals action (`arknova/actions/animals.py`) with all 4 Marine Worlds action-card variants,
//! aquariums, flock animals, admission modifiers, Waza Small bonus/take phases, and release.

use crate::data::{AccommodationKind, AnimalReq, CardDef, GameData};
use crate::effects as E;
use crate::hex::Building;
use crate::ids::{
    ActionKind, BldgId, BonusTile, BuildingKind, CardId, CardType, Continent, Icon, ResourceKind,
    Terrain, WazaKind,
};
use crate::marine::{self, TankAlloc};
use crate::state::{
    ActionKey, AnimalHousing, AnimalModifiers, AnimalPhase, AnimalPlayVerb, Frame, GameState,
    MarineEffectSource, Player, ProjectTarget,
};
use crate::tables as T;
use smallvec::SmallVec;

pub fn animals_count(state: &GameState, p: u8, strength: i32) -> i32 {
    let idx = (strength.clamp(1, 5) - 1) as usize;
    let c = if E::is_upgraded(state, p, ActionKind::Animals) {
        T::ANIMALS_TABLE_II[idx]
    } else {
        T::ANIMALS_TABLE_I[idx]
    };
    c as i32
}

pub fn enclosure_capacity(player: &Player, building: &Building, data: &GameData) -> u8 {
    let extra = if building.size == 3
        && player.has_card(data.special.c272)
        && (building.cells & data.map(player.zoo.map_id).bits.border_mask) != 0
    {
        2
    } else {
        0
    };
    building.capacity() + extra
}

pub fn terrain_ok(player: &Player, cells_mask: u64, card: &CardDef, data: &GameData) -> bool {
    if player.has_card(data.special.c219) {
        return true;
    }
    if card.enc_rock > 0
        && player
            .zoo
            .adjacent_terrain(&data.map(player.zoo.map_id).bits, cells_mask, Terrain::Rock)
            < card.enc_rock
    {
        return false;
    }
    if card.enc_water > 0
        && player.zoo.adjacent_terrain(
            &data.map(player.zoo.map_id).bits,
            cells_mask,
            Terrain::Water,
        ) < card.enc_water
    {
        return false;
    }
    true
}

pub fn animal_allowed(player: &Player, card: &CardDef, data: &GameData) -> bool {
    match player.waza_kind(data.special.c227) {
        Some(WazaKind::Small) => !card.is_large,
        Some(WazaKind::Large) => !card.is_small,
        None => true,
    }
}

pub fn animal_cost(player: &Player, card: &CardDef, data: &GameData) -> i32 {
    let mut pz_matches = 0i32;
    for &tag in &card.tags {
        let cont = match tag {
            Icon::Africa => Some(Continent::Africa),
            Icon::Americas => Some(Continent::Americas),
            Icon::Asia => Some(Continent::Asia),
            Icon::Australia => Some(Continent::Australia),
            Icon::Europe => Some(Continent::Europe),
            _ => None,
        };
        if let Some(c) = cont {
            pz_matches += player.partner_zoos.iter().filter(|&&pz| pz == c).count() as i32;
        }
    }
    let mut reduction = T::PARTNER_ZOO_DISCOUNT * pz_matches;
    if card.is_small && player.has_card(data.special.c229) {
        reduction += 3;
    }
    if card.is_large && player.has_card(data.special.c230) {
        reduction += 4;
    }
    (card.cost - reduction).max(0)
}

/// Exact match to `cards.unmet_requirements(player, card_id)` for Base-game animals.
/// Counts DISTINCT unmet requirement types (e.g. `['bird', 'bird']` counts as 1 unmet when `have < 2`).
pub fn base_unmet_animal_requirements(
    player: &Player,
    card: &CardDef,
    data: &GameData,
) -> usize {
    if card.animal_reqs.is_empty() {
        return 0;
    }
    let icons = player.icons(data);
    let n_unis = player.universities.len() as u8;
    let mut need_icons = [0u8; Icon::COUNT];
    let mut need_unis = 0u8;
    let mut need_pz = false;
    let mut need_anim2 = false;
    let mut need_rep3 = false;
    for &req in &card.animal_reqs {
        match req {
            AnimalReq::PartnerZoo => need_pz = true,
            AnimalReq::AnimalsII => need_anim2 = true,
            AnimalReq::Reputation3 => need_rep3 = true,
            AnimalReq::University => need_unis += 1,
            AnimalReq::Icon(ic) => need_icons[ic.idx()] += 1,
        }
    }
    let mut unmet = 0usize;
    if need_pz {
        let ok = card.tags.iter().any(|&t| {
            let c = match t {
                Icon::Africa => Some(Continent::Africa),
                Icon::Americas => Some(Continent::Americas),
                Icon::Asia => Some(Continent::Asia),
                Icon::Australia => Some(Continent::Australia),
                Icon::Europe => Some(Continent::Europe),
                _ => None,
            };
            c.is_some_and(|cont| player.partner_zoos.contains(&cont))
        });
        if !ok {
            unmet += 1;
        }
    }
    if need_anim2 && !player.is_upgraded(ActionKind::Animals) {
        unmet += 1;
    }
    if need_rep3 && player.reputation < 3 {
        unmet += 1;
    }
    if need_unis > 0 && n_unis < need_unis {
        unmet += 1;
    }
    for i in 0..Icon::COUNT {
        if need_icons[i] > 0 && icons[i] < need_icons[i] {
            unmet += 1;
        }
    }
    unmet
}

pub fn marine_requirements(
    player: &Player,
    card: &CardDef,
    upgraded: bool,
    data: &GameData,
) -> SmallVec<[AnimalReq; 4]> {
    let mut missing = SmallVec::new();
    if card.animal_reqs.is_empty() {
        return missing;
    }
    let icons = player.icons(data);
    let mut used_icons = [0u8; Icon::COUNT];
    let n_unis = player.universities.len() as u8;
    let mut used_unis = 0u8;

    for &need in &card.animal_reqs {
        let met = match need {
            AnimalReq::PartnerZoo => card.tags.iter().any(|&t| {
                let c = match t {
                    Icon::Africa => Some(Continent::Africa),
                    Icon::Americas => Some(Continent::Americas),
                    Icon::Asia => Some(Continent::Asia),
                    Icon::Australia => Some(Continent::Australia),
                    Icon::Europe => Some(Continent::Europe),
                    _ => None,
                };
                c.is_some_and(|cont| player.partner_zoos.contains(&cont))
            }),
            AnimalReq::AnimalsII => upgraded,
            AnimalReq::Reputation3 => player.reputation >= 3,
            AnimalReq::University => {
                let ok = n_unis > used_unis;
                used_unis += 1;
                ok
            }
            AnimalReq::Icon(ic) => {
                let ok = icons[ic.idx()] > used_icons[ic.idx()];
                used_icons[ic.idx()] += 1;
                ok
            }
        };
        if !met {
            missing.push(need);
        }
    }
    missing
}

pub fn housings(player: &Player, card: &CardDef, data: &GameData) -> SmallVec<[(BldgId, u8); 16]> {
    let mut found = SmallVec::new();
    if let Some(size) = card.standard_size {
        for b in &player.zoo.buildings {
            if b.kind == BuildingKind::Enclosure
                && !b.occupied
                && enclosure_capacity(player, b, data) >= size
                && terrain_ok(player, b.cells, card, data)
            {
                found.push((b.id, 0));
            }
        }
        if let Some(flock) = card.flock_size {
            if player.is_marine {
                let has_herd = player.zoo_cards.iter().any(|&other| {
                    if player.is_rescued(other) {
                        return false;
                    }
                    let oc = data.card(other);
                    oc.card_type == CardType::Animal
                        && oc.tags.contains(&Icon::Herbivore)
                        && oc.size >= flock
                });
                if has_herd {
                    let mut occ: SmallVec<[BldgId; 12]> = player
                        .zoo
                        .buildings
                        .iter()
                        .filter(|b| {
                            b.kind == BuildingKind::Enclosure
                                && b.occupied
                                && enclosure_capacity(player, b, data) >= flock
                                && terrain_ok(player, b.cells, card, data)
                        })
                        .map(|b| b.id)
                        .collect();
                    if occ.is_empty() {
                        occ = player
                            .zoo
                            .buildings
                            .iter()
                            .filter(|b| b.kind == BuildingKind::Enclosure && b.occupied)
                            .map(|b| b.id)
                            .collect();
                    }
                    for bid in occ {
                        found.push((bid, 0));
                    }
                }
            } else {
                for b in &player.zoo.buildings {
                    if b.kind == BuildingKind::Enclosure
                        && b.occupied
                        && enclosure_capacity(player, b, data) >= flock
                        && terrain_ok(player, b.cells, card, data)
                        && player.housing.iter().any(|&(other, home, _)| {
                            home == b.id && data.card(other).tags.contains(&Icon::Herbivore)
                        })
                    {
                        found.push((b.id, 0));
                    }
                }
            }
        }
    }
    for entry in &card.accommodations {
        let bkind = match entry.kind {
            AccommodationKind::PettingZoo => BuildingKind::PettingZoo,
            AccommodationKind::ReptileHouse => BuildingKind::ReptileHouse,
            AccommodationKind::Aviary => BuildingKind::Aviary,
            AccommodationKind::Aquarium => continue,
        };
        for b in &player.zoo.buildings {
            // Marine Worlds: Reptile House capacity is 7; Base is b.size (5)!
            let limit = if player.is_marine && b.kind == BuildingKind::ReptileHouse {
                7
            } else {
                b.size
            };
            if b.kind == bkind
                && limit.saturating_sub(b.used) >= entry.capacity
                && terrain_ok(player, b.cells, card, data)
            {
                found.push((b.id, entry.capacity));
            }
        }
    }
    found
}

#[derive(Copy, Clone, Debug)]
struct AnimalCtx {
    upgraded: bool,
    variant: u8,
    strength: i32,
    played: usize,
}

fn unique_reqs(reqs: &[AnimalReq]) -> SmallVec<[AnimalReq; 4]> {
    let mut out = SmallVec::new();
    for &r in reqs {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

fn marine_admission_modifiers(
    player: &Player,
    card: &CardDef,
    ctx: AnimalCtx,
    eff_variant: u8,
    missing: &[AnimalReq],
    allowance: usize,
) -> Vec<AnimalModifiers> {
    let mut by_variant: SmallVec<[Option<AnimalReq>; 5]> = SmallVec::new();
    by_variant.push(None);
    let waiver_thresh = if ctx.upgraded { 3 } else { 5 };
    if eff_variant == 1 && ctx.played == 0 && ctx.strength >= waiver_thresh {
        for req in unique_reqs(&card.animal_reqs) {
            by_variant.push(Some(req));
        }
    }

    let has_ignore_tile = player.has_track_tile(BonusTile::IgnoreAnimalRequirements3);
    let mut out = Vec::new();
    for waiver in by_variant {
        let mut available = card.animal_reqs.clone();
        let mut remaining: SmallVec<[AnimalReq; 4]> = SmallVec::from_slice(missing);
        if let Some(w) = waiver {
            if let Some(pos) = available.iter().position(|&r| r == w) {
                available.remove(pos);
            }
            if let Some(pos) = remaining.iter().position(|&r| r == w) {
                remaining.remove(pos);
            }
        }
        let uniq_avail = unique_reqs(&available);
        let mut camos: SmallVec<[Option<(CardId, AnimalReq)>; 8]> = SmallVec::new();
        camos.push(None);
        for &src in &player.camouflages {
            if src != card.id {
                for &req in &uniq_avail {
                    camos.push(Some((src, req)));
                }
            }
        }
        for camo in camos {
            let camo_helps = usize::from(camo.is_some_and(|(_, r)| remaining.contains(&r)));
            let deficit = remaining.len() - camo_helps;
            let mut tile_choices: SmallVec<[bool; 2]> = SmallVec::new();
            if deficit <= allowance {
                tile_choices.push(false);
            }
            if has_ignore_tile && deficit <= allowance + 3 {
                tile_choices.push(true);
            }
            for use_tile in tile_choices {
                out.push(AnimalModifiers {
                    camouflage: camo,
                    waiver,
                    ignore_req_tile: use_tile,
                    extra_payment: false,
                });
                if eff_variant == 3 && ctx.upgraded {
                    out.push(AnimalModifiers {
                        camouflage: camo,
                        waiver,
                        ignore_req_tile: use_tile,
                        extra_payment: true,
                    });
                }
            }
        }
    }
    out
}

struct PlayCandidate {
    key: ActionKey,
    card_id: CardId,
    spaces: u8,
    cost: i32,
}

fn plays(
    state: &GameState,
    p: u8,
    small_only: bool,
    ctx: AnimalCtx,
    data: &GameData,
) -> Vec<PlayCandidate> {
    let player = &state.players[p as usize];
    let eff_variant = if small_only { 0 } else { ctx.variant };
    let first_discount = if eff_variant == 3 && !ctx.upgraded && ctx.played == 0 {
        2
    } else {
        0
    };

    let mut sources: SmallVec<[(bool, ProjectTarget, CardId, i32); 16]> = SmallVec::new();
    for &c in &player.hand {
        sources.push((false, ProjectTarget::Card(c), c, 0));
    }
    let is_marine = state.is_marine();
    let eff_upgraded = if is_marine {
        ctx.upgraded
    } else {
        E::is_upgraded(state, p, ActionKind::Animals)
    };
    if eff_upgraded && !(is_marine && small_only) {
        for i in E::cards_in_range(state, p) {
            if let Some(c) = state.display[i as usize] {
                sources.push((true, ProjectTarget::Folder(i), c, (i as i32) + 1));
            }
        }
    }

    let mut out = Vec::new();
    for (is_disp, target, cid, extra) in sources {
        let card = data.card(cid);
        if card.card_type != CardType::Animal
            || !animal_allowed(player, card, data)
            || (small_only && card.size > 2)
        {
            continue;
        }
        let cost = (animal_cost(player, card, data) - first_discount).max(0) + extra;
        if cost > player.money {
            continue;
        }
        let inst_mask = data.map(player.zoo.map_id).institute_act_mask;
        let allowance = usize::from(player.has_card(data.special.c263) && card.is_large)
            + usize::from(inst_mask != 0 && (player.zoo.occ_mask & inst_mask) != 0);
        if !is_marine {
            let unmet = base_unmet_animal_requirements(player, card, data);
            if unmet > allowance {
                continue;
            }
            for &(bid, spaces) in &housings(player, card, data) {
                out.push(PlayCandidate {
                    key: ActionKey::AnimalPlay {
                        verb: if is_disp {
                            AnimalPlayVerb::PlayDisplay
                        } else {
                            AnimalPlayVerb::Play
                        },
                        target,
                        housing: AnimalHousing::Building(bid),
                        modifiers: AnimalModifiers::default(),
                    },
                    card_id: cid,
                    spaces,
                    cost,
                });
            }
            continue;
        }
        let missing = marine_requirements(player, card, ctx.upgraded, data);
        let mods_list =
            marine_admission_modifiers(player, card, ctx, eff_variant, &missing, allowance);
        if mods_list.is_empty() {
            continue;
        }
        let aq_allocs = marine::aquarium_allocations(player, card, false, None, &[], data);
        let std_houses = housings(player, card, data);
        if aq_allocs.is_empty() && std_houses.is_empty() {
            continue;
        }
        for modifiers in mods_list {
            let extra_pay = if modifiers.extra_payment { 2 } else { 0 };
            if cost + extra_pay > player.money {
                continue;
            }
            for alloc in &aq_allocs {
                out.push(PlayCandidate {
                    key: ActionKey::AnimalPlay {
                        verb: if is_disp {
                            AnimalPlayVerb::AquariumPlayDisplay
                        } else {
                            AnimalPlayVerb::AquariumPlay
                        },
                        target,
                        housing: AnimalHousing::Aquarium(alloc.clone()),
                        modifiers,
                    },
                    card_id: cid,
                    spaces: 0,
                    cost: cost + extra_pay,
                });
            }
            for &(bid, spaces) in &std_houses {
                out.push(PlayCandidate {
                    key: ActionKey::AnimalPlay {
                        verb: if is_disp {
                            AnimalPlayVerb::PlayDisplay
                        } else {
                            AnimalPlayVerb::Play
                        },
                        target,
                        housing: AnimalHousing::Building(bid),
                        modifiers,
                    },
                    card_id: cid,
                    spaces,
                    cost: cost + extra_pay,
                });
            }
        }
    }
    out
}

fn has_play_for_card(
    player: &Player,
    card: &CardDef,
    cost: i32,
    ctx: AnimalCtx,
    data: &GameData,
) -> bool {
    let inst_mask = data.map(player.zoo.map_id).institute_act_mask;
    let allowance = usize::from(player.has_card(data.special.c263) && card.is_large)
        + usize::from(inst_mask != 0 && (player.zoo.occ_mask & inst_mask) != 0);
    if !player.is_marine {
        return base_unmet_animal_requirements(player, card, data) <= allowance
            && !housings(player, card, data).is_empty();
    }
    let missing = marine_requirements(player, card, ctx.upgraded, data);
    for modifiers in marine_admission_modifiers(player, card, ctx, ctx.variant, &missing, allowance)
    {
        let extra_pay = if modifiers.extra_payment { 2 } else { 0 };
        if cost + extra_pay > player.money {
            continue;
        }
        if !marine::aquarium_allocations(player, card, false, None, &[], data).is_empty()
            || !housings(player, card, data).is_empty()
        {
            return true;
        }
    }
    false
}

pub fn feasible(state: &GameState, p: u8, strength: i32, data: &GameData) -> bool {
    if animals_count(state, p, strength) == 0 {
        return false;
    }
    let player = &state.players[p as usize];
    let ctx = AnimalCtx {
        upgraded: E::is_upgraded(state, p, ActionKind::Animals),
        variant: E::action_variant(state, p, ActionKind::Animals),
        strength,
        played: 0,
    };
    let first_discount = if ctx.variant == 3 && !ctx.upgraded {
        2
    } else {
        0
    };
    if ctx.upgraded {
        for i in E::cards_in_range(state, p) {
            if let Some(cid) = state.display[i as usize] {
                let card = data.card(cid);
                if card.card_type != CardType::Animal || !animal_allowed(player, card, data) {
                    continue;
                }
                let cost =
                    (animal_cost(player, card, data) - first_discount).max(0) + (i as i32) + 1;
                if cost <= player.money && has_play_for_card(player, card, cost, ctx, data) {
                    return true;
                }
            }
        }
    }
    for &cid in &player.hand {
        let card = data.card(cid);
        if card.card_type != CardType::Animal || !animal_allowed(player, card, data) {
            continue;
        }
        let cost = (animal_cost(player, card, data) - first_discount).max(0);
        if cost <= player.money && has_play_for_card(player, card, cost, ctx, data) {
            return true;
        }
    }
    false
}

pub fn start(state: &mut GameState, p: u8, strength: i32, data: &GameData) {
    let upgraded = E::is_upgraded(state, p, ActionKind::Animals);
    let variant = E::action_variant(state, p, ActionKind::Animals);
    let remaining = animals_count(state, p, strength);
    state.push(Frame::ActAnimals {
        player: p,
        remaining,
        played: 0,
        phase: AnimalPhase::Play,
        all_small: true,
        upgraded,
        variant,
        strength,
    });
    if variant == 2 {
        if let Some(ref mut turn) = state.turn {
            turn.after.push(Frame::MarineHunterOffer {
                player: p,
                count: if upgraded { 6 } else { 4 },
            });
        }
    } else if variant == 4 {
        if let Some(ref mut turn) = state.turn {
            turn.after.push(Frame::MarineMark { player: p });
        }
    }
    if upgraded && strength >= T::ANIMALS_II_REPUTATION_STRENGTH {
        if state.is_marine() {
            state.push(Frame::MarineAnimalsReputation { player: p });
        } else {
            E::gain(
                state,
                p,
                ResourceKind::Reputation,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
    }
}

fn small_in_display(state: &GameState, p: u8, data: &GameData) -> SmallVec<[u8; T::DISPLAY_SIZE]> {
    let mut out = SmallVec::new();
    if state.is_marine() {
        for (i, slot) in state.display.iter().enumerate() {
            if let Some(cid) = *slot {
                let c = data.card(cid);
                if c.card_type == CardType::Animal && c.size <= 2 {
                    out.push(i as u8);
                }
            }
        }
    } else {
        for i in E::cards_in_range(state, p) {
            if let Some(cid) = state.display[i as usize] {
                let c = data.card(cid);
                if c.card_type == CardType::Animal && c.size <= 2 {
                    out.push(i);
                }
            }
        }
    }
    out
}

fn advance(state: &mut GameState, data: &GameData) {
    let (p, played, all_small, phase, ctx) = match *state.stack.last().unwrap() {
        Frame::ActAnimals {
            player,
            played,
            all_small,
            phase,
            upgraded,
            variant,
            strength,
            ..
        } => (
            player,
            played,
            all_small,
            phase,
            AnimalCtx {
                upgraded,
                variant,
                strength,
                played,
            },
        ),
        _ => unreachable!(),
    };
    let mut cur_phase = phase;
    if cur_phase == AnimalPhase::Play {
        if !(played > 0 && all_small && state.players[p as usize].has_card(data.special.c228)) {
            state.stack.pop();
            return;
        }
        cur_phase = AnimalPhase::Bonus;
        if let Some(Frame::ActAnimals { ref mut phase, .. }) = state.stack.last_mut() {
            *phase = AnimalPhase::Bonus;
        }
        if !plays(state, p, true, ctx, data).is_empty() {
            return;
        }
    }
    if cur_phase == AnimalPhase::Bonus {
        if let Some(Frame::ActAnimals { ref mut phase, .. }) = state.stack.last_mut() {
            *phase = AnimalPhase::Take;
        }
        if !small_in_display(state, p, data).is_empty() {
            return;
        }
    }
    state.stack.pop();
}

pub fn options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let Frame::ActAnimals {
        player: p,
        played,
        phase,
        upgraded,
        variant,
        strength,
        ..
    } = *frame
    else {
        unreachable!()
    };
    if phase == AnimalPhase::Take {
        let mut opts: Vec<ActionKey> = small_in_display(state, p, data)
            .into_iter()
            .map(ActionKey::TakeSmall)
            .collect();
        if state.is_marine() {
            opts.push(ActionKey::Skip);
        } else if opts.is_empty() {
            opts.push(ActionKey::Done);
        }
        return opts;
    }
    let ctx = AnimalCtx {
        upgraded,
        variant,
        strength,
        played,
    };
    let mut out: Vec<ActionKey> = plays(state, p, phase == AnimalPhase::Bonus, ctx, data)
        .into_iter()
        .map(|cand| cand.key)
        .collect();
    if played > 0 || out.is_empty() || phase == AnimalPhase::Bonus {
        out.push(ActionKey::Done);
    }
    out
}

pub fn apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let (p, played, phase, upgraded, variant, strength) = match *state.stack.last().unwrap() {
        Frame::ActAnimals {
            player,
            played,
            phase,
            upgraded,
            variant,
            strength,
            ..
        } => (player, played, phase, upgraded, variant, strength),
        _ => unreachable!(),
    };
    if matches!(option, ActionKey::Done)
        || (state.is_marine() && matches!(option, ActionKey::Skip) && phase == AnimalPhase::Take)
    {
        if phase == AnimalPhase::Take {
            state.stack.pop();
        } else {
            advance(state, data);
        }
        return;
    }
    if let ActionKey::TakeSmall(folder) = *option {
        state.stack.pop();
        let c = E::take_from_display(state, folder as usize, data);
        E::to_hand(state, p, c, true);
        return;
    }

    let ctx = AnimalCtx {
        upgraded,
        variant,
        strength,
        played,
    };
    let cand = plays(state, p, phase == AnimalPhase::Bonus, ctx, data)
        .into_iter()
        .find(|m| m.key == *option)
        .expect("chosen animal play not found");

    let ActionKey::AnimalPlay {
        verb,
        target,
        ref housing,
        modifiers,
    } = *option
    else {
        unreachable!()
    };

    if let Some((src, _)) = modifiers.camouflage {
        let camos = &mut state.players[p as usize].camouflages;
        if let Some(pos) = camos.iter().position(|&c| c == src) {
            camos.remove(pos);
        }
    }
    if modifiers.waiver.is_some() {
        if let Some(Frame::ActAnimals {
            ref mut remaining, ..
        }) = state.stack.last_mut()
        {
            *remaining = 1;
        }
    }
    if modifiers.ignore_req_tile {
        state.players[p as usize].mark_track_tile_used(BonusTile::IgnoreAnimalRequirements3);
    }

    // Check own_mark BEFORE take_from_display pops display_marks!
    let own_mark = variant == 4
        && upgraded
        && verb.is_display()
        && state.display_mark_of(cand.card_id) == Some(p);

    state.players[p as usize].money -= cand.cost;
    match target {
        ProjectTarget::Card(cid) => {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == cid).unwrap();
            hand.remove(pos);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: cid,
                }
            });
        }
        ProjectTarget::Folder(folder) => {
            E::take_from_display(state, folder as usize, data);
        }
    }

    let mut filled_cells: Option<u64> = None;
    let mut continent_dest: SmallVec<[BldgId; 4]> = SmallVec::new();
    match housing {
        AnimalHousing::Aquarium(alloc) => {
            marine::change_aquarium_load(&mut state.players[p as usize], alloc, 1);
            state.players[p as usize].add_aquarium_animal(cand.card_id);
            for &(bid, _) in alloc {
                continent_dest.push(bid);
            }
        }
        AnimalHousing::Building(bid) => {
            let pl = &mut state.players[p as usize];
            let b = &mut pl.zoo.buildings[*bid as usize];
            let mut trigger_cont = false;
            if b.kind == BuildingKind::Enclosure {
                if !b.occupied {
                    filled_cells = Some(b.cells);
                    trigger_cont = true;
                }
                b.occupied = true;
            } else {
                b.used += cand.spaces;
                trigger_cont = true;
            }
            if trigger_cont {
                continent_dest.push(*bid);
            }
            pl.set_housing(cand.card_id, *bid, cand.spaces);
        }
    }

    let icons_before = state.players[p as usize].icons(data);
    state.players[p as usize].zoo_cards.push(cand.card_id);
    let card = data.card(cand.card_id);
    let new_remaining = if let Some(Frame::ActAnimals {
        ref mut remaining,
        ref mut played,
        ref mut all_small,
        ..
    }) = state.stack.last_mut()
    {
        *remaining -= 1;
        *played += 1;
        *all_small = *all_small && card.size <= 2;
        *remaining
    } else {
        0
    };

    if !state.is_marine() {
        let cur_ctx = AnimalCtx {
            upgraded,
            variant,
            strength,
            played: played + 1,
        };
        if phase != AnimalPhase::Play
            || new_remaining <= 0
            || plays(state, p, false, cur_ctx, data).is_empty()
        {
            advance(state, data);
        }
        let src = MarineEffectSource::Card(cand.card_id);
        if card.appeal_for(false) != 0 {
            E::gain(state, p, ResourceKind::Appeal, card.appeal_for(false), src, data);
        }
        if card.conservation_for(false) != 0 {
            E::gain(state, p, ResourceKind::Conservation, card.conservation_for(false), src, data);
        }
        if card.reputation != 0 {
            E::gain(state, p, ResourceKind::Reputation, card.reputation, src, data);
        }
        let c227 = data.special.c227;
        match state.players[p as usize].waza_kind(c227) {
            Some(WazaKind::Small) if card.is_small => {
                E::gain(state, p, ResourceKind::Appeal, 2, MarineEffectSource::Card(c227), data);
            }
            Some(WazaKind::Large) if card.is_large => {
                E::gain(state, p, ResourceKind::Appeal, 4, MarineEffectSource::Card(c227), data);
            }
            _ => {}
        }
        if let Some(fcells) = filled_cells {
            let mdef = data.map(state.map_id_for(p));
            if mdef.obs_tower_mask != 0
                && (mdef.bits.neighbors_of_mask(fcells) & mdef.obs_tower_mask) != 0
            {
                E::gain(state, p, ResourceKind::Appeal, 2, MarineEffectSource::Static("obs_tower"), data);
            }
        }
        if !continent_dest.is_empty() && state.map_id_for(p) == crate::ids::MapId::Plan9 {
            E::queue_continent_arrival(state, p, cand.card_id, &continent_dest, data);
        }
        crate::abilities::resolve_base(state, p, cand.card_id, data);
        let mut played_icons: SmallVec<[(Icon, u8); 6]> = SmallVec::new();
        let picons = card.printed_icons_for(false);
        for ic in Icon::ALL {
            let n = picons[ic.idx()];
            if n > 0 {
                played_icons.push((ic, n));
            }
        }
        E::icons_played(state, p, &played_icons, &icons_before, data);
        return;
    }

    state.push(Frame::MarineAnimalContinue { player: p });
    E::with_marine_collector(state, p, false, data, |st| {
        marine::queue_animal_effects(st, p, cand.card_id, modifiers.extra_payment, own_mark, data);
        // Printed icons trigger
        let mut played_icons: SmallVec<[(Icon, u8); 6]> = SmallVec::new();
        for ic in Icon::ALL {
            let n = card.printed_icons[ic.idx()];
            if n > 0 {
                played_icons.push((ic, n));
            }
        }
        E::icons_played(st, p, &played_icons, &icons_before, data);
        // Waza Special Assignment (#227) appeal bonus on animal played
        let c227 = data.special.c227;
        match st.players[p as usize].waza_kind(c227) {
            Some(WazaKind::Small) if card.is_small => {
                E::gain(
                    st,
                    p,
                    ResourceKind::Appeal,
                    2,
                    MarineEffectSource::Card(c227),
                    data,
                );
            }
            Some(WazaKind::Large) if card.is_large => {
                E::gain(
                    st,
                    p,
                    ResourceKind::Appeal,
                    4,
                    MarineEffectSource::Card(c227),
                    data,
                );
            }
            _ => {}
        }
        // ON_ENCLOSURE_FILLED: Map 1a Observation Tower (+2 appeal when filling an enclosure adjacent to tower)
        if let Some(fcells) = filled_cells {
            let mdef = data.map(st.map_id_for(p));
            if mdef.obs_tower_mask != 0
                && (mdef.bits.neighbors_of_mask(fcells) & mdef.obs_tower_mask) != 0
            {
                E::gain(
                    st,
                    p,
                    ResourceKind::Appeal,
                    2,
                    MarineEffectSource::Static("obs_tower"),
                    data,
                );
            }
        }
        if !continent_dest.is_empty() {
            E::queue_continent_arrival(st, p, cand.card_id, &continent_dest, data);
        }
    });
}

pub fn marine_animal_continue(state: &mut GameState, data: &GameData) {
    state.stack.pop();
    let (p, phase, remaining, ctx) = match *state.stack.last().unwrap() {
        Frame::ActAnimals {
            player,
            phase,
            remaining,
            played,
            upgraded,
            variant,
            strength,
            ..
        } => (
            player,
            phase,
            remaining,
            AnimalCtx {
                upgraded,
                variant,
                strength,
                played,
            },
        ),
        _ => unreachable!(),
    };
    if phase != AnimalPhase::Play || remaining <= 0 || plays(state, p, false, ctx, data).is_empty()
    {
        advance(state, data);
    }
}

pub fn release_animal(
    state: &mut GameState,
    p: u8,
    card_id: CardId,
    ordinary: Option<BldgId>,
    alloc: &TankAlloc,
    data: &GameData,
) {
    if !state.is_marine() {
        let pl = &mut state.players[p as usize];
        let pos = pl.zoo_cards.iter().position(|&c| c == card_id).unwrap();
        pl.zoo_cards.remove(pos);
        let hpos = pl.housing.iter().position(|&(c, _, _)| c == card_id).unwrap();
        let (_, bid, spaces) = pl.housing.remove(hpos);
        pl.appeal = (pl.appeal - data.card(card_id).appeal_for(false)).max(0);
        if pl.zoo.buildings[bid as usize].kind == BuildingKind::Enclosure {
            pl.zoo.buildings[bid as usize].occupied =
                pl.housing.iter().any(|&(_, h, _)| h == bid);
        } else {
            pl.zoo.buildings[bid as usize].used -= spaces;
        }
        state.discard.push(card_id);
        return;
    }
    let pl = &mut state.players[p as usize];
    marine::free_housing(pl, card_id, ordinary, alloc);
    let pos = pl.zoo_cards.iter().position(|&c| c == card_id).unwrap();
    pl.zoo_cards.remove(pos);
    pl.appeal = (pl.appeal - data.card(card_id).appeal).max(0);
    let pouched = pl.pop_pouch_cards(card_id);
    state.discard.extend_from_slice(&pouched);
    state.discard.push(card_id);
    if !pouched.is_empty() {
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PouchRelease {
                player: p,
                source: card_id,
                cards: pouched.to_vec(),
            }
        });
    }
}
