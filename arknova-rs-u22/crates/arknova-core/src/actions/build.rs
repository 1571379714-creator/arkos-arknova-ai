//! Build action (`arknova/actions/build.py`) with all 4 Marine Worlds action-card variants.

use crate::data::GameData;
use crate::effects as E;
use crate::ids::{ActionKind, BuildingKind, ResourceKind};
use crate::state::{ActionKey, BuildVerb, Frame, GameState, MarineEffectSource, Player};
use crate::tables as T;
use smallvec::SmallVec;

const SIDE_I: [(BuildingKind, u8); 8] = [
    (BuildingKind::Kiosk, 1),
    (BuildingKind::Pavilion, 1),
    (BuildingKind::Enclosure, 1),
    (BuildingKind::Enclosure, 2),
    (BuildingKind::Enclosure, 3),
    (BuildingKind::Enclosure, 4),
    (BuildingKind::Enclosure, 5),
    (BuildingKind::PettingZoo, 3),
];
const SIDE_II_EXTRA: [(BuildingKind, u8); 2] =
    [(BuildingKind::ReptileHouse, 5), (BuildingKind::Aviary, 5)];
const AQUARIUMS: [(BuildingKind, u8); 2] = [
    (BuildingKind::SmallAquarium, 2),
    (BuildingKind::LargeAquarium, 5),
];

fn terrain_price(
    player: &Player,
    cells_mask: u64,
    upgraded: bool,
    used: i32,
    data: &GameData,
) -> Option<(i32, i32)> {
    let bits = &data.map(player.zoo.map_id).bits;
    let terrain = (cells_mask & (bits.water_mask | bits.rock_mask)).count_ones() as i32;
    let mut price = T::BUILD_COST_PER_SPACE * (cells_mask.count_ones() as i32);
    let credited = if player.has_card(data.special.c219) {
        if upgraded {
            terrain.min(1 - used)
        } else {
            0
        }
    } else if terrain + used > 1 {
        return None;
    } else {
        if !upgraded {
            price += 2 * terrain;
        }
        terrain
    };
    if price <= player.money {
        Some((price, credited))
    } else {
        None
    }
}

fn price_for(
    player: &Player,
    cells_mask: u64,
    variant: u8,
    upgraded: bool,
    terrain_used: i32,
    data: &GameData,
) -> Option<(i32, i32)> {
    if variant == 4 {
        terrain_price(player, cells_mask, upgraded, terrain_used, data)
    } else {
        Some((
            T::BUILD_COST_PER_SPACE * (cells_mask.count_ones() as i32),
            0,
        ))
    }
}

fn extra_placements(
    state: &GameState,
    p: u8,
    variant: u8,
    upgraded: bool,
    data: &GameData,
) -> Vec<u64> {
    let player = &state.players[p as usize];
    let min_money = if upgraded { 2 } else { 3 };
    if (variant != 1 && variant != 2) || player.money < min_money {
        return Vec::new();
    }
    let kind = if variant == 1 {
        BuildingKind::Pavilion
    } else {
        BuildingKind::Kiosk
    };
    player.zoo.legal_placements(
        data.map(player.zoo.map_id),
        kind,
        1,
        upgraded,
        0,
        0,
        0,
        true,
        player.has_card(data.special.c219),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn candidates(
    state: &GameState,
    p: u8,
    budget: i32,
    built: &[(BuildingKind, u8)],
    variant: u8,
    terrain: i32,
    upgraded: bool,
    data: &GameData,
) -> Vec<(BuildingKind, u8, Vec<u64>)> {
    let player = &state.players[p as usize];
    let any_terrain = player.has_card(data.special.c219);
    let mut kinds: SmallVec<[(BuildingKind, u8); 12]> = SmallVec::new();
    kinds.extend_from_slice(&SIDE_I);
    if upgraded {
        kinds.extend_from_slice(&SIDE_II_EXTRA);
    }
    if state.is_marine() {
        kinds.extend_from_slice(&AQUARIUMS);
    }

    let mut out = Vec::new();
    for (kind, size) in kinds {
        let repeatable = variant == 3 && upgraded && kind == BuildingKind::Enclosure;
        if (size as i32) > budget || (!repeatable && built.contains(&(kind, size))) {
            continue;
        }
        if T::BUILD_COST_PER_SPACE * (size as i32) > player.money {
            continue;
        }
        let need_water = u8::from(kind.is_aquarium());
        let mut spots = player.zoo.legal_placements(
            data.map(player.zoo.map_id),
            kind,
            size,
            upgraded,
            0,
            need_water,
            0,
            true,
            any_terrain,
            variant == 4,
        );
        if variant == 4 {
            spots.retain(|&m| terrain_price(player, m, upgraded, terrain, data).is_some());
        }
        if !spots.is_empty() {
            out.push((kind, size, spots));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn has_any_candidate(
    state: &GameState,
    p: u8,
    budget: i32,
    built: &[(BuildingKind, u8)],
    variant: u8,
    terrain: i32,
    upgraded: bool,
    data: &GameData,
) -> bool {
    let player = &state.players[p as usize];
    let any_terrain = player.has_card(data.special.c219);
    let mut kinds: SmallVec<[(BuildingKind, u8); 12]> = SmallVec::new();
    kinds.extend_from_slice(&SIDE_I);
    if upgraded {
        kinds.extend_from_slice(&SIDE_II_EXTRA);
    }
    if state.is_marine() {
        kinds.extend_from_slice(&AQUARIUMS);
    }

    for (kind, size) in kinds {
        let repeatable = variant == 3 && upgraded && kind == BuildingKind::Enclosure;
        if (size as i32) > budget || (!repeatable && built.contains(&(kind, size))) {
            continue;
        }
        if T::BUILD_COST_PER_SPACE * (size as i32) > player.money {
            continue;
        }
        let need_water = u8::from(kind.is_aquarium());
        let spots = player.zoo.legal_placements(
            data.map(player.zoo.map_id),
            kind,
            size,
            upgraded,
            0,
            need_water,
            0,
            true,
            any_terrain,
            variant == 4,
        );
        if variant == 4 {
            if spots
                .iter()
                .any(|&m| terrain_price(player, m, upgraded, terrain, data).is_some())
            {
                return true;
            }
        } else if !spots.is_empty() {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn engineer_candidates(
    state: &GameState,
    p: u8,
    built: &[(BuildingKind, u8)],
    upgraded: bool,
    engineer_used: bool,
    variant: u8,
    terrain: i32,
    extra_done: bool,
    data: &GameData,
) -> Vec<(BuildingKind, u8, Vec<u64>)> {
    let player = &state.players[p as usize];
    if engineer_used || !player.has_card(data.special.c217) {
        return Vec::new();
    }
    let mut uniq: SmallVec<[(BuildingKind, u8); 8]> = SmallVec::new();
    for &item in built {
        if !uniq.contains(&item) {
            uniq.push(item);
        }
    }
    if extra_done {
        let extra_item = (
            if variant == 1 {
                BuildingKind::Pavilion
            } else {
                BuildingKind::Kiosk
            },
            1u8,
        );
        if !uniq.contains(&extra_item) {
            uniq.push(extra_item);
        }
    }
    let any_terrain = player.has_card(data.special.c219);
    let mut out = Vec::new();
    for (kind, size) in uniq {
        if !kind.is_engineer_kind() || T::BUILD_COST_PER_SPACE * (size as i32) > player.money {
            continue;
        }
        let mut spots = player.zoo.legal_placements(
            data.map(player.zoo.map_id),
            kind,
            size,
            upgraded,
            0,
            0,
            0,
            true,
            any_terrain,
            variant == 4,
        );
        if variant == 4 {
            spots.retain(|&m| price_for(player, m, variant, upgraded, terrain, data).is_some());
        }
        if !spots.is_empty() {
            out.push((kind, size, spots));
        }
    }
    out
}

pub fn feasible(state: &GameState, p: u8, strength: i32, data: &GameData) -> bool {
    let variant = E::action_variant(state, p, ActionKind::Build);
    let upgraded = E::is_upgraded(state, p, ActionKind::Build);
    let budget = strength + i32::from(variant == 3);
    has_any_candidate(state, p, budget, &[], variant, 0, upgraded, data)
        || !extra_placements(state, p, variant, upgraded, data).is_empty()
}

pub fn start(state: &mut GameState, p: u8, strength: i32) {
    let variant = E::action_variant(state, p, ActionKind::Build);
    let upgraded = E::is_upgraded(state, p, ActionKind::Build);
    state.push(Frame::ActBuild {
        player: p,
        budget: strength + i32::from(variant == 3),
        built: SmallVec::new(),
        upgraded,
        normal_done: false,
        engineer_used: false,
        variant,
        terrain: 0,
        extra_done: false,
    });
}

fn can_continue(state: &GameState, frame: &Frame, data: &GameData) -> bool {
    let Frame::ActBuild {
        player: p,
        budget,
        ref built,
        upgraded,
        normal_done,
        engineer_used,
        variant,
        terrain,
        extra_done,
    } = *frame
    else {
        return false;
    };
    let eff_up = upgraded && E::is_upgraded(state, p, ActionKind::Build);
    let normal_open = !normal_done
        && budget > 0
        && has_any_candidate(state, p, budget, built, variant, terrain, eff_up, data);
    if normal_open {
        return true;
    }
    if !engineer_candidates(
        state,
        p,
        built,
        upgraded,
        engineer_used,
        variant,
        terrain,
        extra_done,
        data,
    )
    .is_empty()
    {
        return true;
    }
    let extra_possible = !extra_done && (variant == 1 || variant == 2);
    extra_possible && !extra_placements(state, p, variant, upgraded, data).is_empty()
}

pub fn options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let Frame::ActBuild {
        player: p,
        budget,
        ref built,
        upgraded,
        normal_done,
        engineer_used,
        variant,
        terrain,
        extra_done,
    } = *frame
    else {
        unreachable!()
    };
    let mut out = Vec::with_capacity(64);
    if !normal_done {
        let eff_up = upgraded && E::is_upgraded(state, p, ActionKind::Build);
        for (kind, size, spots) in
            candidates(state, p, budget, built, variant, terrain, eff_up, data)
        {
            for mask in spots {
                out.push(ActionKey::Build {
                    verb: BuildVerb::Build,
                    kind,
                    size,
                    cells: mask,
                });
            }
        }
    }
    for (kind, size, spots) in engineer_candidates(
        state,
        p,
        built,
        upgraded,
        engineer_used,
        variant,
        terrain,
        extra_done,
        data,
    ) {
        for mask in spots {
            out.push(ActionKey::Build {
                verb: BuildVerb::Engineer,
                kind,
                size,
                cells: mask,
            });
        }
    }
    if !extra_done {
        let kind = if variant == 1 {
            BuildingKind::Pavilion
        } else {
            BuildingKind::Kiosk
        };
        for mask in extra_placements(state, p, variant, upgraded, data) {
            out.push(ActionKey::Build {
                verb: BuildVerb::BuildExtra,
                kind,
                size: 1,
                cells: mask,
            });
        }
    }
    if !built.is_empty() || extra_done {
        out.push(ActionKey::Done);
    } else if out.is_empty() {
        out.push(ActionKey::Skip);
    }
    out
}

pub fn apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let ActionKey::Build {
        verb,
        kind,
        size,
        cells,
    } = *option
    else {
        state.stack.pop();
        return;
    };
    let frame_idx = state.stack.len() - 1;
    let (p, upgraded, variant, terrain_used) = match state.stack[frame_idx] {
        Frame::ActBuild {
            player,
            upgraded,
            variant,
            terrain,
            ..
        } => (player, upgraded, variant, terrain),
        _ => unreachable!(),
    };

    let (price, credited) = if verb == BuildVerb::BuildExtra {
        (if upgraded { 2 } else { 3 }, 0)
    } else {
        price_for(
            &state.players[p as usize],
            cells,
            variant,
            upgraded,
            terrain_used,
            data,
        )
        .expect("illegal build price")
    };
    state.players[p as usize].money -= price;

    let is_marine = state.is_marine();
    let has_engineer = state.players[p as usize].has_card(data.special.c217);
    let finished = {
        let Frame::ActBuild {
            ref mut budget,
            ref mut built,
            ref mut normal_done,
            ref mut engineer_used,
            ref mut terrain,
            ref mut extra_done,
            ..
        } = state.stack[frame_idx]
        else {
            unreachable!()
        };
        *terrain += credited;
        match verb {
            BuildVerb::BuildExtra => *extra_done = true,
            BuildVerb::Engineer => *engineer_used = true,
            BuildVerb::Build => {
                *budget -= size as i32;
                built.push((kind, size));
                if !upgraded || *budget <= 0 {
                    *normal_done = true;
                }
            }
            BuildVerb::Place => unreachable!(),
        }
        // Marine: engineer_possible is `!engineer_used`; Base checks `has_engineer && !engineer_used`.
        let engineer_possible = if is_marine {
            !*engineer_used
        } else {
            has_engineer && !*engineer_used
        };
        let extra_possible = !*extra_done && (variant == 1 || variant == 2);
        *normal_done && !engineer_possible && !extra_possible
    };

    if finished {
        state.stack.pop();
    }
    if credited > 0 && upgraded {
        E::gain(
            state,
            p,
            ResourceKind::Money,
            2,
            MarineEffectSource::Static("gain"),
            data,
        );
    }
    E::place_building(state, p, kind, size, cells, None, 1, data);

    if !finished {
        if state.is_marine() && state.stack.len() != frame_idx + 1 {
            // Marine rewards pushed frames above ActBuild; re-check once they settle.
            state
                .stack
                .insert(frame_idx + 1, Frame::BuildContinue { player: p });
        } else if !can_continue(state, &state.stack[frame_idx], data) {
            state.stack.remove(frame_idx);
        }
    }
}

pub fn build_continue(state: &mut GameState, data: &GameData) {
    state.stack.pop();
    if let Some(top) = state.stack.last() {
        if !can_continue(state, top, data) {
            state.stack.pop();
        }
    }
}
