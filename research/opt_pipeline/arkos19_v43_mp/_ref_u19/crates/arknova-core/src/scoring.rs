//! Marine Worlds conservation project metrics, endgame scoring, and zero-mutation `projected_final_vps`.
//! Exact match to `arknova/marine_scoring.py`, `arknova/engine.py:_final_scoring`, and `arknova/rl/endgame.py:29-100`.

use crate::data::{BoardObjectiveKind, EndgameScoringSpec, GameData, MetricSpec};
use crate::hex::Zoo;
use crate::ids::{CardId, CardType, Continent, Icon, SupportRow, MAX_PLAYERS};
use crate::state::GameState;
use smallvec::SmallVec;

#[inline]
fn icon_to_continent(icon: Icon) -> Option<Continent> {
    match icon {
        Icon::Africa => Some(Continent::Africa),
        Icon::Americas => Some(Continent::Americas),
        Icon::Asia => Some(Continent::Asia),
        Icon::Australia => Some(Continent::Australia),
        Icon::Europe => Some(Continent::Europe),
        _ => None,
    }
}

pub fn metric(state: &GameState, seat: usize, spec: &MetricSpec, data: &GameData) -> i32 {
    let player = &state.players[seat];
    match spec {
        MetricSpec::CountIcons { tag, .. } => player.icons(data)[tag.idx()] as i32,
        MetricSpec::DistinctAnimalTags(inc) => {
            let icons = player.icons(data);
            inc.iter().filter(|&&t| icons[t.idx()] > 0).count() as i32
        }
        MetricSpec::DistinctContinentTags => {
            let icons = player.icons(data);
            Icon::CONTINENTS
                .iter()
                .filter(|&&t| icons[t.idx()] > 0)
                .count() as i32
        }
        MetricSpec::CountAnimals { min_size, max_size } => player
            .zoo_cards
            .iter()
            .filter(|&&cid| {
                let c = data.card(cid);
                c.card_type == CardType::Animal && c.size >= *min_size && c.size <= *max_size
            })
            .count() as i32,
        MetricSpec::ExistsAnimalWithMatchingPartner { animal_tag } => {
            let found = player.zoo_cards.iter().any(|&cid| {
                let c = data.card(cid);
                c.card_type == CardType::Animal
                    && c.tags.contains(animal_tag)
                    && c.tags.iter().any(|&t| {
                        icon_to_continent(t).is_some_and(|cont| player.partner_zoos.contains(&cont))
                    })
            });
            i32::from(found)
        }
        MetricSpec::ReleaseAnimal { .. } | MetricSpec::IndependentBoardObjectives => 0,
        MetricSpec::SupportedProjects => player.support_history.len() as i32,
        MetricSpec::EmptyBuildableHexes => {
            (data.map(player.zoo.map_id).bits.plain_mask & !player.zoo.occ_mask).count_ones() as i32
        }
        MetricSpec::TrackReputation => player.reputation,
        MetricSpec::PlayedSponsorCards => player
            .zoo_cards
            .iter()
            .filter(|&&cid| data.card(cid).card_type == CardType::Sponsor)
            .count() as i32,
        MetricSpec::StrictlyMoreIconsThanRightNeighbor {
            tags,
            partner_weight,
        } => {
            let icons = player.icons(data);
            let n = state.n_players();
            let right_seat = (seat + n - 1) % n;
            let right_icons = state.players[right_seat].icons(data);
            let mut count = 0;
            for &t in tags {
                let has_partner =
                    icon_to_continent(t).is_some_and(|cont| player.partner_zoos.contains(&cont));
                let own_val =
                    (icons[t.idx()] as i32) + (*partner_weight - 1) * i32::from(has_partner);
                if own_val > (right_icons[t.idx()] as i32) {
                    count += 1;
                }
            }
            count
        }
        MetricSpec::MaximumIconsAmongEligibleTags {
            tags,
            excluded_projects,
        } => {
            let icons = player.icons(data);
            let mut excluded_mask: u16 = 0;
            for (cid, row, tag_str) in &player.support_history {
                if *row == SupportRow::Base && excluded_projects.contains(cid) {
                    if let Some(ic) = Icon::parse(tag_str) {
                        excluded_mask |= 1u16 << (ic.idx() as u32);
                    }
                }
            }
            tags.iter()
                .filter(|&&t| (excluded_mask & (1u16 << (t.idx() as u32))) == 0)
                .map(|&t| icons[t.idx()] as i32)
                .max()
                .unwrap_or(0)
        }
        MetricSpec::MinBuildingCounts(kinds) => kinds
            .iter()
            .map(|&k| player.zoo.count(k) as i32)
            .min()
            .unwrap_or(0),
        MetricSpec::DistinctBuildingShapes => {
            let mut keys: Vec<SmallVec<[(i8, i8); 5]>> =
                Vec::with_capacity(player.zoo.buildings.len());
            for b in &player.zoo.buildings {
                if b.cells != 0 {
                    let k = data.map(player.zoo.map_id).bits.shape_key(b.cells);
                    if !keys.contains(&k) {
                        keys.push(k);
                    }
                }
            }
            keys.len() as i32
        }
        MetricSpec::CountPrintedConditions => player
            .zoo_cards
            .iter()
            .filter(|&&cid| !player.is_rescued(cid))
            .map(|&cid| {
                let c = data.card(cid);
                if c.card_type == CardType::Animal {
                    c.animal_reqs.len() as i32
                } else {
                    c.printed_condition_count as i32
                }
            })
            .sum(),
    }
}

pub fn board_condition(zoo: &Zoo, kind: BoardObjectiveKind, data: &GameData) -> bool {
    let bits = &data.map(zoo.map_id).bits;
    match kind {
        BoardObjectiveKind::EveryBuildableHexCovered => zoo.is_fully_covered(bits),
        BoardObjectiveKind::EveryBorderBuildableHexCovered => {
            let border_buildable = bits.plain_mask & bits.border_mask;
            (border_buildable & !zoo.occ_mask) == 0
        }
        BoardObjectiveKind::EveryWaterHexAdjacent => {
            let occ = zoo.occ_mask;
            let mut m = bits.water_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if (occ & ((1u64 << idx) | bits.nbr_mask[idx])) == 0 {
                    return false;
                }
            }
            true
        }
        BoardObjectiveKind::EveryRockHexAdjacent => {
            let occ = zoo.occ_mask;
            let mut m = bits.rock_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if (occ & ((1u64 << idx) | bits.nbr_mask[idx])) == 0 {
                    return false;
                }
            }
            true
        }
    }
}

pub fn final_conservation_and_value(
    state: &GameState,
    seat: usize,
    card_id: CardId,
    data: &GameData,
) -> (i32, Option<i32>) {
    let spec = data
        .card(card_id)
        .endgame
        .as_ref()
        .expect("final_conservation called on non-endgame card");
    match &spec.scoring {
        EndgameScoringSpec::SumSatisfied(objs) => {
            let cons = objs
                .iter()
                .filter(|&&(kind, _)| board_condition(&state.players[seat].zoo, kind, data))
                .map(|&(_, c)| c)
                .sum();
            (cons, None)
        }
        EndgameScoringSpec::Threshold(thresholds) => {
            let value = metric(state, seat, &spec.metric, data);
            let cons = thresholds
                .iter()
                .filter(|&&(min_v, _)| value >= min_v)
                .map(|&(_, c)| c)
                .max()
                .unwrap_or(0);
            (cons, Some(value))
        }
        EndgameScoringSpec::PerQualifyingTag {
            conservation_each,
            cap,
        } => {
            let value = metric(state, seat, &spec.metric, data);
            let cons = (value * *conservation_each).min(*cap);
            (cons, Some(value))
        }
    }
}

pub fn final_conservation(state: &GameState, seat: usize, card_id: CardId, data: &GameData) -> i32 {
    final_conservation_and_value(state, seat, card_id, data).0
}

/// Base-game final scoring for endgame cards `001`..`011` (`final_scoring.py` + `encode.py:_final_progress`).
/// Returns `(conservation_points, progress_ratio_0_to_1)`.
pub fn base_final_conservation_and_progress(
    state: &GameState,
    seat: usize,
    card_id: CardId,
    data: &GameData,
) -> (i32, f32) {
    let player = &state.players[seat];
    let num = data.card(card_id).card_num;
    let bits = &data.map(player.zoo.map_id).bits;
    match num {
        4 => {
            // Architectural Zoo (004): exact `mapinfo.py` formulas!
            // `connected_terrain`: next_to_building(zoo, c) for all water/rock cells
            // `all_border_connected`: every empty border plain cell is next_to_building
            let all_water = (bits.water_mask & !player.zoo.occ_adj_mask) == 0;
            let all_rock = (bits.rock_mask & !player.zoo.occ_adj_mask) == 0;
            let empty_border = bits.plain_mask & bits.border_mask & !player.zoo.occ_mask;
            let all_border = (empty_border & !player.zoo.occ_adj_mask) == 0;
            let full = player.zoo.is_fully_covered(bits);
            let pts = i32::from(all_water) + i32::from(all_rock) + i32::from(all_border) + i32::from(full);
            (pts, (pts as f64 / 4.0) as f32)
        }
        9 => {
            // Diverse Species Zoo (009): 7 Base ANIMAL_CATEGORIES strictly > right neighbor
            let n = state.n_players();
            let right_seat = (seat + n - 1) % n;
            let mine = player.icons(data);
            let theirs = state.players[right_seat].icons(data);
            let more = Icon::BASE_ANIMAL_CATEGORIES
                .iter()
                .filter(|&&cat| mine[cat.idx()] > theirs[cat.idx()])
                .count() as i32;
            let pts = more.min(4);
            (pts, (pts as f64 / 4.0) as f32)
        }
        _ => {
            let (count, tiers): (i32, &[(i32, i32)]) = match num {
                1 => (
                    player.zoo_cards.iter().filter(|&&c| data.card(c).is_large).count() as i32,
                    &[(1, 1), (2, 2), (4, 3), (5, 4)],
                ),
                2 => (
                    player.zoo_cards.iter().filter(|&&c| data.card(c).is_small).count() as i32,
                    &[(3, 1), (6, 2), (8, 3), (10, 4)],
                ),
                3 => (
                    player.icons(data)[Icon::Science.idx()] as i32,
                    &[(3, 1), (4, 2), (5, 3), (6, 4)],
                ),
                5 => (
                    player.projects_supported() as i32,
                    &[(3, 1), (4, 2), (5, 3), (6, 4)],
                ),
                6 => (
                    (bits.plain_mask & !player.zoo.occ_mask).count_ones() as i32,
                    &[(6, 1), (12, 2), (18, 3), (24, 4)],
                ),
                7 => (player.reputation, &[(6, 1), (9, 2), (12, 3), (15, 4)]),
                8 => (
                    player
                        .zoo_cards
                        .iter()
                        .filter(|&&c| data.card(c).card_type == CardType::Sponsor)
                        .count() as i32,
                    &[(3, 1), (6, 2), (8, 3), (10, 4)],
                ),
                10 => (
                    player.icons(data)[Icon::Rock.idx()] as i32,
                    &[(1, 1), (3, 2), (5, 3), (7, 4)],
                ),
                11 => (
                    player.icons(data)[Icon::Water.idx()] as i32,
                    &[(2, 1), (4, 2), (6, 3), (8, 4)],
                ),
                _ => return (0, 0.0),
            };
            let mut pts = 0i32;
            let mut max_t = 1i32;
            for &(th, c) in tiers {
                if th > max_t {
                    max_t = th;
                }
                if count >= th {
                    pts = c;
                }
            }
            pts = pts.min(4);
            let prog = ((count as f64) / (max_t.max(1) as f64)).clamp(0.0, 1.0) as f32;
            (pts, prog)
        }
    }
}

/// Promo endgame scoring matching `promo.score_endgame`.
pub fn score_promo_endgame(state: &mut GameState, data: &GameData) {
    if state.promo_packs == 0 {
        return;
    }
    let n = state.n_players();
    let sp = &data.special;
    let appeal: SmallVec<[i32; MAX_PLAYERS]> = state.players.iter().map(|pl| pl.appeal).collect();
    for p in 0..n {
        if state.players[p].has_card(sp.c281) {
            let lower = appeal.iter().filter(|&&other| other < appeal[p]).count() as i32;
            state.players[p].appeal += (2 * lower).min(4);
        }
        if state.players[p].has_card(sp.c282) {
            let persons = state.players[p]
                .zoo_cards
                .iter()
                .filter(|&&cid| data.card(cid).is_person_sponsor)
                .count() as i32;
            state.players[p].conservation += persons / 5;
        }
    }
}

/// Sponsor endgame scoring hook (all 80 Marine sponsors + Promo #281/#282).
pub fn score_sponsor_endgame_card(
    state: &mut GameState,
    seat: usize,
    cid: CardId,
    data: &GameData,
) {
    crate::sponsors::score_endgame_card(state, seat, cid, data);
}

/// Applies complete final scoring (`engine.py:958-979`).
pub fn apply_final_scoring(state: &mut GameState, data: &GameData, keep_best_if_undiscarded: bool) {
    // 1. Promo endgame (uses pre-endgame appeal ordering)
    score_promo_endgame(state, data);

    let n = state.n_players();
    let is_marine = state.is_marine();
    let keep_one = keep_best_if_undiscarded && !state.final_card_discarded;

    // 2. Marine final scoring cards
    if is_marine {
        let mut totals = [0i32; MAX_PLAYERS];
        for p in 0..n {
            let fcs = &state.players[p].final_cards;
            if fcs.is_empty() {
                totals[p] = 0;
            } else if keep_one && fcs.len() > 1 {
                totals[p] = fcs
                    .iter()
                    .map(|&cid| final_conservation(state, p, cid, data))
                    .max()
                    .unwrap_or(0);
            } else {
                totals[p] = fcs
                    .iter()
                    .map(|&cid| final_conservation(state, p, cid, data))
                    .sum();
            }
        }
        for p in 0..n {
            state.players[p].conservation += totals[p];
        }
    }

    // 3. Sponsor endgame effects (and Base final_cards)
    for p in 0..n {
        let zc = state.players[p].zoo_cards.clone();
        for cid in zc {
            score_sponsor_endgame_card(state, p, cid, data);
        }
        if !is_marine {
            let fcs = state.players[p].final_cards.clone();
            if keep_one && fcs.len() > 1 {
                let best_c = fcs
                    .iter()
                    .map(|&cid| base_final_conservation_and_progress(state, p, cid, data).0)
                    .max()
                    .unwrap_or(0);
                state.players[p].conservation += best_c;
            } else {
                for cid in fcs {
                    let pts = base_final_conservation_and_progress(state, p, cid, data).0;
                    state.players[p].conservation += pts;
                }
            }
        }
    }

    // 4. Marine #274 (compares post-sponsor appeal across players)
    if is_marine {
        let c274 = data.special.c274;
        let appeal: SmallVec<[i32; MAX_PLAYERS]> = state.players.iter().map(|pl| pl.appeal).collect();
        for p in 0..n {
            if state.players[p].has_card(c274) {
                let higher = appeal.iter().filter(|&&other| other > appeal[p]).count() as i32;
                state.players[p].appeal += 2 * higher;
            }
        }
    }
}

/// Zero-mutation exact projected final VPs matching `arknova/rl/endgame.py:29-100`.
pub fn projected_final_vps(state: &GameState, data: &GameData) -> SmallVec<[f32; MAX_PLAYERS]> {
    if state.over {
        return state
            .players
            .iter()
            .map(|pl| pl.victory_points() as f32)
            .collect();
    }
    let mut tmp = state.clone();
    apply_final_scoring(&mut tmp, data, true);
    tmp.players
        .iter()
        .map(|pl| pl.victory_points() as f32)
        .collect()
}

/// Winners matching `engine.py:984-988` (highest score; tie-break by `projects_supported`).
pub fn winners(state: &GameState) -> SmallVec<[u8; MAX_PLAYERS]> {
    let scores = state
        .scores
        .as_ref()
        .expect("winners called before game over");
    let n = state.n_players();
    let key = |p: usize| (scores[p], state.players[p].projects_supported());
    let best = (0..n).map(key).max().unwrap();
    let mut out = SmallVec::new();
    for p in 0..n {
        if key(p) == best {
            out.push(p as u8);
        }
    }
    out
}
