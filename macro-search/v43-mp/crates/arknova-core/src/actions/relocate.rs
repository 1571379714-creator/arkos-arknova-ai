//! Moving animals into a newly built Aquarium, Reptile House, or Aviary (`arknova/actions/relocate.py`).

use crate::actions::animals as animals_act;
use crate::data::GameData;
use crate::ids::{BldgId, BuildingKind, CardId, CardType};
use crate::marine::{self, TankAlloc};
use crate::state::{ActionKey, Frame, GameState};
use smallvec::{smallvec, SmallVec};

pub fn base_movable(
    state: &GameState,
    p: u8,
    bldg_id: BldgId,
    data: &GameData,
) -> SmallVec<[(CardId, u8); 12]> {
    let player = &state.players[p as usize];
    let bldg = player.zoo.buildings[bldg_id as usize];
    let mut found = SmallVec::new();
    for &(cid, home, _) in &player.housing {
        if player.zoo.buildings[home as usize].kind != BuildingKind::Enclosure {
            continue;
        }
        let card = data.card(cid);
        for acc in &card.accommodations {
            let matches_kind = match acc.kind {
                crate::data::AccommodationKind::ReptileHouse => {
                    bldg.kind == BuildingKind::ReptileHouse
                }
                crate::data::AccommodationKind::Aviary => bldg.kind == BuildingKind::Aviary,
                _ => false,
            };
            if matches_kind
                && bldg.size.saturating_sub(bldg.used) >= acc.capacity
                && animals_act::terrain_ok(player, bldg.cells, card, data)
            {
                found.push((cid, acc.capacity));
            }
        }
    }
    found
}

pub fn base_move_options(
    state: &GameState,
    p: u8,
    bldg_id: BldgId,
    data: &GameData,
) -> Vec<ActionKey> {
    let mut out: Vec<ActionKey> = base_movable(state, p, bldg_id, data)
        .into_iter()
        .map(|(cid, _)| ActionKey::Move(cid))
        .collect();
    out.push(ActionKey::Done);
    out
}

pub fn base_move_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    if matches!(option, ActionKey::Done) {
        state.stack.pop();
        return;
    }
    let ActionKey::Move(cid) = *option else {
        panic!("bad option {option:?} for MoveAnimals");
    };
    let (p, bldg_id) = match *state.stack.last().unwrap() {
        Frame::MoveAnimals { player, building } => (player, building),
        _ => unreachable!(),
    };
    let spaces = base_movable(state, p, bldg_id, data)
        .into_iter()
        .find(|&(c, _)| c == cid)
        .expect("chosen animal not movable")
        .1;
    let pl = &mut state.players[p as usize];
    let old_home = pl.housing_of(cid).expect("missing housing").0;
    pl.zoo.buildings[old_home as usize].occupied = false;
    pl.zoo.buildings[bldg_id as usize].used += spaces;
    pl.set_housing(cid, bldg_id, spaces);
    if base_movable(state, p, bldg_id, data).is_empty() {
        state.stack.pop();
    }
    if state.map_id_for(p) == crate::ids::MapId::Plan9 {
        crate::effects::queue_continent_arrival(state, p, cid, &[bldg_id], data);
    }
}

pub fn after_special_built(state: &mut GameState, p: u8, bldg_id: BldgId, data: &GameData) {
    let kind = state.players[p as usize].zoo.buildings[bldg_id as usize].kind;
    if state.is_marine() {
        let is_aq = kind.tank_limit().is_some();
        if is_aq {
            let player = &mut state.players[p as usize];
            let previously_built = player.aquarium_built
                || player
                    .zoo
                    .buildings
                    .iter()
                    .any(|b| b.id != bldg_id && b.kind.tank_limit().is_some());
            player.aquarium_built = true;
            if previously_built {
                return;
            }
        }
        if (is_aq || matches!(kind, BuildingKind::ReptileHouse | BuildingKind::Aviary))
            && !marine_moves(state, p, bldg_id, &[], data).is_empty()
        {
            state.push(Frame::MoveAquarium {
                player: p,
                building: bldg_id,
                moved: SmallVec::new(),
            });
        }
        return;
    }
    if matches!(kind, BuildingKind::ReptileHouse | BuildingKind::Aviary)
        && !base_movable(state, p, bldg_id, data).is_empty()
    {
        state.push(Frame::MoveAnimals {
            player: p,
            building: bldg_id,
        });
    }
}

pub fn marine_moves(
    state: &GameState,
    p: u8,
    destination: BldgId,
    moved: &[CardId],
    data: &GameData,
) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let bldg = player.zoo.buildings[destination as usize];
    let is_aquarium = bldg.kind.tank_limit().is_some();
    let mut out = Vec::new();
    for &card_id in &player.zoo_cards {
        if moved.contains(&card_id) || player.is_rescued(card_id) {
            continue;
        }
        let card = data.card(card_id);
        if card.card_type != CardType::Animal {
            continue;
        }
        let targets: Vec<TankAlloc> = if is_aquarium {
            marine::aquarium_allocations(player, card, false, None, &[], data)
        } else {
            animals_act::housings(player, card, data)
                .into_iter()
                .filter(|&(b, _)| b == destination)
                .map(|(b, n)| smallvec![(b, n)])
                .collect()
        };
        if targets.is_empty() && !is_aquarium {
            continue;
        }
        for (ordinary, source) in marine::housing_sources(player, card, Some(destination), data) {
            let choices = if is_aquarium && !source.is_empty() {
                marine::aquarium_allocations(player, card, false, None, &source, data)
            } else {
                targets.clone()
            };
            for target in choices {
                if target.iter().any(|&(tank, _)| tank == destination) {
                    out.push(ActionKey::MigrateAquarium {
                        animal: card_id,
                        source: source.clone(),
                        target,
                        ordinary,
                    });
                }
            }
        }
    }
    out
}

pub fn aquarium_options(
    state: &GameState,
    p: u8,
    building: BldgId,
    moved: &[CardId],
    data: &GameData,
) -> Vec<ActionKey> {
    let mut out = marine_moves(state, p, building, moved, data);
    out.push(ActionKey::Skip);
    out
}

pub fn aquarium_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    if matches!(option, ActionKey::Skip) {
        state.stack.pop();
        return;
    }
    let ActionKey::MigrateAquarium {
        animal,
        ref source,
        ref target,
        ordinary,
    } = *option
    else {
        panic!("bad option {option:?} for MoveAquarium");
    };
    let (p, building) = match *state.stack.last().unwrap() {
        Frame::MoveAquarium {
            player, building, ..
        } => (player, building),
        _ => unreachable!(),
    };
    let pl = &mut state.players[p as usize];
    marine::free_housing(pl, animal, ordinary, source);
    marine::change_aquarium_load(pl, target, 1);
    if pl.zoo.buildings[building as usize]
        .kind
        .tank_limit()
        .is_some()
    {
        pl.add_aquarium_animal(animal);
    } else {
        let (bid, spaces) = target[0];
        pl.set_housing(animal, bid, spaces);
    }
    let moved_snapshot = {
        let Frame::MoveAquarium { ref mut moved, .. } = *state.stack.last_mut().unwrap() else {
            unreachable!()
        };
        moved.push(animal);
        moved.clone()
    };
    if marine_moves(state, p, building, &moved_snapshot, data).is_empty() {
        state.stack.pop();
    }
    // Queue Plan 9 continent arrival AFTER mutating/popping `MoveAquarium`, matching Python
    // `relocate.py:105-110` stack order (MapContinentReward sits strictly above remaining MoveAquarium)!
    if ordinary.is_some() {
        let dest_ids: smallvec::SmallVec<[crate::ids::BldgId; 4]> =
            target.iter().map(|&(b, _)| b).collect();
        crate::effects::queue_continent_arrival(state, p, animal, &dest_ids, data);
    }
}
