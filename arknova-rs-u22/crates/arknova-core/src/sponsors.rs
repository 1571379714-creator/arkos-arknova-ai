//! All 80 Marine Worlds sponsors + Promo #281/#282:
//! requirements, immediates, icon triggers, terrain build hooks, break incomes, endgames,
//! and special sponsor choice/auto handlers (`marine_sponsors.py`, `sponsor_effects.py`,
//! `sponsor_rules.py`, `promo.py`, `mapinfo.py`).

use crate::actions::association;
use crate::actions::sponsors as sponsors_act;
use crate::data::{CardDef, GameData, SponsorReq};
use crate::effects as E;
use crate::hex::Zoo;
use crate::ids::{
    ActionKind, BldgId, BuildingKind, CardId, CardType, Icon, ResourceKind, Terrain, WazaKind,
    PROMO_DICE_TOWER_2024,
};
use crate::state::{
    ActionKey, CardTokenVal, Frame, GameState, MarineEffectItem, MarineEffectOp, MarineEffectSource,
};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};

// ---- MapInfo bitmask helpers (`arknova/mapinfo.py` & `sponsor_effects.py`) --

/// `_terrain_counts`: Marine counts uncovered cells adjacent to buildings;
/// Base (`mapinfo.connected_terrain`) counts ALL terrain cells adjacent to (or covered by) buildings.
fn terrain_counts(state: &GameState, zoo: &Zoo, terrain: Terrain, data: &GameData) -> (i32, i32) {
    let bits = &data.map(zoo.map_id).bits;
    let t_mask = match terrain {
        Terrain::Water => bits.water_mask,
        Terrain::Rock => bits.rock_mask,
        Terrain::Plain => bits.plain_mask,
    };
    if state.is_marine() {
        match terrain {
            Terrain::Water => {
                let active = (bits.water_mask & !zoo.occ_mask) | zoo.tunnel_water_mask;
                let connected =
                    (active & (zoo.occ_adj_mask | zoo.tunnel_water_mask)).count_ones() as i32;
                let total = active.count_ones() as i32;
                (connected, total - connected)
            }
            _ => {
                let uncovered = t_mask & !zoo.occ_mask;
                let connected = (uncovered & zoo.occ_adj_mask).count_ones() as i32;
                let total = uncovered.count_ones() as i32;
                (connected, total - connected)
            }
        }
    } else {
        // mapinfo.connected_terrain: next_to_building(zoo, c) = any(n in zoo.cell_owner for n in neighbors(c))
        let connected = (t_mask & zoo.occ_adj_mask).count_ones() as i32;
        let total = t_mask.count_ones() as i32;
        (connected, total - connected)
    }
}

/// `mapinfo.connected_empty_border(zoo)`: empty plain border spaces adjacent to a building.
fn connected_empty_border(zoo: &Zoo, data: &GameData) -> i32 {
    let bits = &data.map(zoo.map_id).bits;
    let empty_border = bits.plain_mask & bits.border_mask & !zoo.occ_mask;
    (empty_border & zoo.occ_adj_mask).count_ones() as i32
}

/// `mapinfo.bonus_spaces(zoo)`: `(connected, unconnected)` uncovered plain spaces with a bonus.
fn bonus_spaces(zoo: &Zoo, data: &GameData) -> (i32, i32) {
    let mut bonus_plain = 0u64;
    for cell in &data.map(zoo.map_id).cells {
        if cell.terrain == Terrain::Plain && cell.bonus.is_some() {
            bonus_plain |= cell.id.bit();
        }
    }
    let uncovered = bonus_plain & !zoo.occ_mask;
    let connected = (uncovered & zoo.occ_adj_mask).count_ones() as i32;
    let total = uncovered.count_ones() as i32;
    (connected, total - connected)
}

/// Connected components of empty plain spaces -> `sum(comp_size // 6)` (Marine `#260` endgame).
fn empty_components_conservation(zoo: &Zoo, data: &GameData) -> i32 {
    let bits = &data.map(zoo.map_id).bits;
    let mut unvisited = bits.plain_mask & !zoo.occ_mask;
    let mut total = 0i32;
    while unvisited != 0 {
        let seed_bit = 1u64 << unvisited.trailing_zeros();
        unvisited &= !seed_bit;
        let mut frontier = seed_bit;
        let mut comp_size = 1i32;
        while frontier != 0 {
            let idx = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let next = bits.nbr_mask[idx] & unvisited;
            if next != 0 {
                unvisited &= !next;
                frontier |= next;
                comp_size += next.count_ones() as i32;
            }
        }
        total += comp_size / 6;
    }
    total
}

// ---- Registry predicates ----------------------------------------------------

#[inline]
pub const fn is_marine_port(num: u16) -> bool {
    matches!(
        num,
        207 | 208
            | 225
            | 226
            | 227
            | 250
            | 261
            | 262
            | 265
            | 266
            | 267
            | 268
            | 269
            | 270
            | 271
            | 272
            | 273
            | 274
            | 275
            | 276
            | 277
            | 278
            | 279
            | 280
    )
}

#[inline]
pub const fn has_marine_immediate(num: u16) -> bool {
    if is_marine_port(num) {
        matches!(
            num,
            207 | 208 | 225 | 227 | 262 | 265 | 267 | 268 | 272 | 273 | 275 | 276 | 280
        )
    } else {
        // MARINE_IMMEDIATE + non-PORT IMMEDIATE (excluding BREEDING 215/218 and OKAPI 253)
        matches!(
            num,
            201 | 203
                | 204
                | 206
                | 209
                | 210
                | 211
                | 212
                | 213
                | 214
                | 216
                | 219
                | 220
                | 222
                | 224
                | 228
                | 229
                | 230
                | 231
                | 232
                | 233
                | 234
                | 235
                | 241
                | 242
                | 254
                | 258
                | 259
                | 260
                | 263
                | 264
        )
    }
}

#[inline]
pub const fn has_break_income(num: u16) -> bool {
    matches!(
        num,
        201 | 206 | 209 | 220 | 231 | 232 | 233 | 234 | 235 | 257 | 265 | 274 | 281
    )
}

// ---- Requirements (`marine_sponsors.py:16-38`) ------------------------------

pub fn meets_requirements(state: &GameState, p: u8, card: &CardDef, data: &GameData) -> bool {
    if card.sponsor_reqs.is_empty() {
        return true;
    }
    let player = &state.players[p as usize];
    let icons = player.icons(data);
    for &req in &card.sponsor_reqs {
        let ok = match req {
            SponsorReq::IconAtLeast(ic, cnt) => icons[ic.idx()] >= cnt,
            SponsorReq::BuildingAtLeast(bk, cnt) => player.zoo.count(bk) >= cnt as usize,
            SponsorReq::PartnerZoosAtLeast(cnt) => player.partner_zoos.len() >= cnt as usize,
            SponsorReq::ActionUpgraded(act) => E::is_upgraded(state, p, act),
            SponsorReq::TrackAtMostAppeal(max_a) => player.appeal <= max_a,
            SponsorReq::TrackAtLeastReputation(min_r) => player.reputation >= min_r,
        };
        if !ok {
            return false;
        }
    }
    true
}

// ---- Card tokens & Okapi Stable (`sponsor_rules.py:293-333`) ----------------

pub fn init_card_tokens(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    if num == 215 || num == 218 {
        state.players[p as usize].setdefault_card_token(card_id, CardTokenVal::Int(2));
    } else if num == 253 {
        state.players[p as usize].setdefault_card_token(card_id, CardTokenVal::Int(3));
    }
}

pub fn has_okapi_playable(state: &GameState, p: u8, data: &GameData) -> bool {
    let player = &state.players[p as usize];
    player.hand.iter().any(|&c| {
        let lvl = (data.card(c).level + E::hollywood_level_delta(state, p, data)).max(0);
        sponsors_act::can_play(state, p, c, data) && player.money >= lvl
    })
}

pub fn run_marine_okapi(state: &mut GameState, p: u8, data: &GameData) {
    let c253 = data.special.c253;
    let tokens = state.players[p as usize].card_token_int(c253);
    if tokens <= 0 {
        return;
    }
    if has_okapi_playable(state, p, data) {
        state.push(Frame::PaidSponsor {
            player: p,
            token_card: Some(c253),
            free_people: false,
        });
    }
}

pub fn base_okapi_options(state: &GameState, p: u8, data: &GameData) -> Vec<ActionKey> {
    let c253 = data.special.c253;
    let mut out = Vec::with_capacity(2);
    if state.players[p as usize].card_token_int(c253) > 0 && has_okapi_playable(state, p, data) {
        out.push(ActionKey::Yes);
    }
    out.push(ActionKey::No);
    out
}

pub fn base_okapi_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    if matches!(option, ActionKey::Yes) {
        state.players[p as usize].dec_card_token(data.special.c253);
        state.push(Frame::PaidSponsor {
            player: p,
            token_card: None,
            free_people: false,
        });
    }
}

// ---- Promo hook (`promo.py:15-27`) ------------------------------------------

pub fn promo_on_sponsor_played(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    if (state.promo_packs & PROMO_DICE_TOWER_2024) == 0 || !data.card(card_id).is_person_sponsor {
        return;
    }
    let c282 = data.special.c282;
    if card_id == c282 {
        E::search_deck(state, p, |cid| data.card(cid).is_person_sponsor, true);
    }
    let n = state.n_players();
    for step in 0..n {
        let owner = ((p as usize + step) % n) as u8;
        if state.players[owner as usize].has_card(c282) {
            E::gain(
                state,
                owner,
                ResourceKind::Money,
                2,
                MarineEffectSource::Static("gain"),
                data,
            );
            E::gain(
                state,
                owner,
                ResourceKind::Appeal,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
    }
}

// ---- Immediate effects (`marine_sponsors.py:41-85` + `sponsor_effects.py`) --

/// Base-game `E.IMMEDIATE[card_id]` (excludes `MARINE_IMMEDIATE` and `MARINE_PORT`!).
pub fn run_base_immediate(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    let src = MarineEffectSource::Card(card_id);
    let icons = state.players[p as usize].icons(data);
    match num {
        201 | 254 => E::gain(state, p, ResourceKind::Card, 1, src, data),
        203 => {
            let amt = match state.players[p as usize].universities.len() {
                0 => 0,
                1 => 2,
                2 => 5,
                _ => 10,
            };
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        204 => E::gain(state, p, ResourceKind::Money, 2 * (icons[Icon::Science.idx()] as i32), src, data),
        206 => {
            let amt = 2 * (state.players[p as usize].projects_supported() as i32);
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        207 => {
            let distinct = Icon::BASE_ZOO_ICONS
                .iter()
                .filter(|&&ic| icons[ic.idx()] > 0)
                .count() as i32;
            let half = distinct / 2;
            let n_p = state.n_players();
            for q in 0..n_p {
                if q as u8 != p {
                    E::gain(state, q as u8, ResourceKind::Money, 2 * half, src, data);
                }
            }
            E::gain(state, p, ResourceKind::Conservation, half, src, data);
        }
        208 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Science.idx()] as i32, src, data),
        209 | 224 | 225 => E::gain(state, p, ResourceKind::XToken, 1, src, data),
        210 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Americas.idx()] as i32, src, data),
        211 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Europe.idx()] as i32, src, data),
        212 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Australia.idx()] as i32, src, data),
        213 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Asia.idx()] as i32, src, data),
        214 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Africa.idx()] as i32, src, data),
        215 | 218 => {
            for cid in [data.special.c215, data.special.c218] {
                if state.players[p as usize].has_card(cid) {
                    state.players[p as usize].setdefault_card_token(cid, CardTokenVal::Int(2));
                }
            }
        }
        216 => E::gain(state, p, ResourceKind::Worker, 1, src, data),
        219 => {
            let amt = 2 * ((icons[Icon::Water.idx()] + icons[Icon::Rock.idx()]) as i32);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        220 => E::gain(state, p, ResourceKind::Money, 3, src, data),
        222 => {
            let n = (icons[Icon::Science.idx()] as i32).min(3);
            let n_p = state.n_players();
            for q in 0..n_p {
                if q as u8 != p {
                    E::gain(state, q as u8, ResourceKind::Money, 2 * n, src, data);
                }
            }
            E::gain(state, p, ResourceKind::Conservation, n, src, data);
        }
        227 => state.push(Frame::WazaKind { player: p }),
        228 => {
            let smalls = state.players[p as usize]
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_small)
                .count() as i32;
            E::gain(state, p, ResourceKind::Money, 2 * smalls, src, data);
        }
        229 => {
            let smalls = state.players[p as usize]
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_small)
                .count() as i32;
            E::gain(state, p, ResourceKind::Appeal, smalls, src, data);
        }
        230 => {
            let larges = state.players[p as usize]
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_large)
                .count() as i32;
            E::gain(state, p, ResourceKind::Appeal, 2 * larges, src, data);
        }
        231 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Primate.idx()] as i32, src, data),
        232 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Reptile.idx()] as i32, src, data),
        233 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Bird.idx()] as i32, src, data),
        234 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Predator.idx()] as i32, src, data),
        235 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Herbivore.idx()] as i32, src, data),
        241 => E::gain(state, p, ResourceKind::Appeal, icons[Icon::Water.idx()] as i32, src, data),
        242 => E::gain(state, p, ResourceKind::Appeal, 3 * ((icons[Icon::Rock.idx()] as i32) / 2), src, data),
        253 => {
            state.players[p as usize].setdefault_card_token(data.special.c253, CardTokenVal::Int(3));
        }
        258 => {
            let amt = terrain_counts(state, &state.players[p as usize].zoo, Terrain::Water, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        259 => {
            let amt = terrain_counts(state, &state.players[p as usize].zoo, Terrain::Rock, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        260 => {
            let amt = connected_empty_border(&state.players[p as usize].zoo, data);
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        262 => {
            let distinct = Icon::BASE_ZOO_ICONS
                .iter()
                .filter(|&&ic| icons[ic.idx()] > 0)
                .count() as i32;
            E::gain(state, p, ResourceKind::Money, 2 * distinct, src, data);
        }
        263 => state.push(Frame::FreeBuild {
            player: p,
            kinds: smallvec![(BuildingKind::Enclosure, 5)],
            left: 0,
        }),
        264 => {
            let amt = bonus_spaces(&state.players[p as usize].zoo, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        _ => {}
    }
}

pub fn run_immediate(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    let src = MarineEffectSource::Card(card_id);
    if is_marine_port(num) {
        let icons = state.players[p as usize].icons(data);
        let distinct_zoo = Icon::ZOO_ICONS
            .iter()
            .filter(|&&ic| icons[ic.idx()] > 0)
            .count() as i32;
        match num {
            207 => {
                let half = distinct_zoo / 2;
                E::gain(state, p, ResourceKind::Conservation, half, src, data);
                let n_p = state.n_players();
                for q in 0..n_p {
                    if q as u8 != p {
                        E::gain(state, q as u8, ResourceKind::Money, 2 * half, src, data);
                    }
                }
            }
            208 => E::gain(
                state,
                p,
                ResourceKind::Appeal,
                icons[Icon::Science.idx()] as i32,
                src,
                data,
            ),
            225 => E::gain(state, p, ResourceKind::XToken, 1, src, data),
            227 => state.push(Frame::MarineSponsorWaza { player: p }),
            262 => E::gain(state, p, ResourceKind::Money, 2 * distinct_zoo, src, data),
            265 => state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::Kiosk, 1)],
                left: 0,
            }),
            267 => {
                let zoo = &state.players[p as usize].zoo;
                let built = zoo.count(BuildingKind::Kiosk) + zoo.count(BuildingKind::Pavilion);
                let amt = if built >= 7 {
                    5
                } else if built >= 4 {
                    3
                } else {
                    i32::from(built > 0)
                };
                E::gain(state, p, ResourceKind::Appeal, amt, src, data);
            }
            268 => {
                let eu = icons[Icon::Europe.idx()];
                let amt = if eu >= 5 {
                    10
                } else if eu >= 3 {
                    5
                } else if eu > 0 {
                    2
                } else {
                    0
                };
                E::gain(state, p, ResourceKind::Money, amt, src, data);
            }
            272 => state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::Enclosure, 3)],
                left: 0,
            }),
            273 => {
                let cost = association::donation_cost(state, p, 0, false, data);
                if state.players[p as usize].money >= cost {
                    state.push(Frame::MarineSponsorDonate { player: p });
                }
            }
            275 => {
                let cands: Vec<CardId> = state
                    .discard
                    .iter()
                    .copied()
                    .filter(|&cid| {
                        let c = data.card(cid);
                        c.card_type == CardType::Animal && c.tags.contains(&Icon::Pet)
                    })
                    .collect();
                if !cands.is_empty() {
                    state.push(Frame::MarineSponsorPets {
                        player: p,
                        cards: cands,
                    });
                }
            }
            276 => {
                state.push(Frame::MarineSponsorPavilions { player: p });
                state.push(Frame::FreeBuild {
                    player: p,
                    kinds: smallvec![(BuildingKind::Pavilion, 1)],
                    left: 0,
                });
            }
            280 => {
                state.push(Frame::FreeBuild {
                    player: p,
                    kinds: smallvec![(BuildingKind::Pavilion, 1)],
                    left: 0,
                });
                state.push(Frame::FreeBuild {
                    player: p,
                    kinds: smallvec![(BuildingKind::Kiosk, 1)],
                    left: 0,
                });
                state.push(Frame::MarineReconstructLift {
                    player: p,
                    selected: SmallVec::new(),
                });
            }
            _ => {}
        }
        return;
    }

    // Non-PORT MARINE_IMMEDIATE + IMMEDIATE
    let player = &state.players[p as usize];
    let icons = player.icons(data);
    match num {
        201 | 254 => E::gain(state, p, ResourceKind::Card, 1, src, data),
        203 => {
            let amt = match player.universities.len() {
                0 => 0,
                1 => 2,
                2 => 5,
                _ => 10,
            };
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        204 => E::gain(
            state,
            p,
            ResourceKind::Money,
            2 * (icons[Icon::Science.idx()] as i32),
            src,
            data,
        ),
        206 => {
            let amt = 2 * (player.projects_supported() as i32);
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        209 | 224 => E::gain(state, p, ResourceKind::XToken, 1, src, data),
        210 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Americas.idx()] as i32,
            src,
            data,
        ),
        211 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Europe.idx()] as i32,
            src,
            data,
        ),
        212 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Australia.idx()] as i32,
            src,
            data,
        ),
        213 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Asia.idx()] as i32,
            src,
            data,
        ),
        214 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Africa.idx()] as i32,
            src,
            data,
        ),
        216 => E::gain(state, p, ResourceKind::Worker, 1, src, data),
        219 => {
            let amt = 2 * ((icons[Icon::Water.idx()] + icons[Icon::Rock.idx()]) as i32);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        220 => E::gain(state, p, ResourceKind::Money, 3, src, data),
        222 => {
            let n = (icons[Icon::Science.idx()] as i32).min(3);
            let n_p = state.n_players();
            for q in 0..n_p {
                if q as u8 != p {
                    E::gain(state, q as u8, ResourceKind::Money, 2 * n, src, data);
                }
            }
            E::gain(state, p, ResourceKind::Conservation, n, src, data);
        }
        228 => {
            let smalls = player
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_small)
                .count() as i32;
            E::gain(state, p, ResourceKind::Money, 2 * smalls, src, data);
        }
        229 => {
            let smalls = player
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_small)
                .count() as i32;
            E::gain(state, p, ResourceKind::Appeal, smalls, src, data);
        }
        230 => {
            let larges = player
                .zoo_cards
                .iter()
                .filter(|&&c| data.card(c).is_large)
                .count() as i32;
            E::gain(state, p, ResourceKind::Appeal, 2 * larges, src, data);
        }
        231 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Primate.idx()] as i32,
            src,
            data,
        ),
        232 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Reptile.idx()] as i32,
            src,
            data,
        ),
        233 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Bird.idx()] as i32,
            src,
            data,
        ),
        234 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Predator.idx()] as i32,
            src,
            data,
        ),
        235 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Herbivore.idx()] as i32,
            src,
            data,
        ),
        241 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            icons[Icon::Water.idx()] as i32,
            src,
            data,
        ),
        242 => E::gain(
            state,
            p,
            ResourceKind::Appeal,
            3 * ((icons[Icon::Rock.idx()] as i32) / 2),
            src,
            data,
        ),
        258 => {
            let amt = terrain_counts(state, &player.zoo, Terrain::Water, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        259 => {
            let amt = terrain_counts(state, &player.zoo, Terrain::Rock, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        260 => {
            let amt = connected_empty_border(&player.zoo, data);
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        263 => state.push(Frame::FreeBuild {
            player: p,
            kinds: smallvec![(BuildingKind::Enclosure, 5)],
            left: 0,
        }),
        264 => {
            let amt = bonus_spaces(&player.zoo, data).0;
            E::gain(state, p, ResourceKind::Appeal, amt, src, data);
        }
        _ => {}
    }
}

// ---- Icon triggers (`marine_sponsors.py:87-121` + `sponsor_effects.py`) -----

fn run_free_build_trigger(
    state: &mut GameState,
    p: u8,
    kind: BuildingKind,
    size: u8,
    data: &GameData,
) {
    let player = &state.players[p as usize];
    let spots = player.zoo.legal_placements(
        data.map(player.zoo.map_id),
        kind,
        size,
        player.is_upgraded(ActionKind::Build),
        0,
        0,
        0,
        true,
        player.has_card(data.special.c219),
        false,
    );
    if !spots.is_empty() {
        state.push(Frame::FreeBuild {
            player: p,
            kinds: smallvec![(kind, size)],
            left: 0,
        });
    }
}

fn offer_pick_draw(state: &mut GameState, p: u8, draw_n: usize, keep: usize) {
    let mut revealed = Vec::with_capacity(draw_n);
    for _ in 0..draw_n {
        if let Some(c) = E::draw_from_deck(state) {
            revealed.push(c);
        }
    }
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

pub fn run_marine_icon_trigger(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    let src = MarineEffectSource::Card(card_id);
    match num {
        210 => run_free_build_trigger(state, p, BuildingKind::Kiosk, 1, data),
        211 => run_free_build_trigger(state, p, BuildingKind::Enclosure, 1, data),
        213 => run_free_build_trigger(state, p, BuildingKind::Pavilion, 1, data),
        212 => {
            if !state.players[p as usize].hand.is_empty() {
                state.push(Frame::AbPouch { player: p, left: 1 });
            }
        }
        249 => offer_pick_draw(state, p, 2, 1),
        250 => {
            if !state.players[p as usize].hand.is_empty() {
                state.push(Frame::AbSun { player: p, left: 2 });
            }
        }
        252 => {
            let preds = state.players[p as usize].icons(data)[Icon::Predator.idx()] as usize;
            E::run_hunter(state, p, preds, data);
        }
        262 => {
            E::gain(state, p, ResourceKind::Appeal, 1, src, data);
            E::gain(state, p, ResourceKind::Money, 2, src, data);
        }
        269 => state.push(Frame::MarineSponsorExpand { player: p }),
        270 => state.push(Frame::MarineSponsorExpedition { player: p }),
        _ => panic!("unknown marine icon trigger #{num}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn own_icon_gain(
    state: &mut GameState,
    owner: u8,
    p: u8,
    card_id: CardId,
    count: u8,
    kind: ResourceKind,
    amount: i32,
    data: &GameData,
) {
    if owner != p || count == 0 {
        return;
    }
    let src = MarineEffectSource::Card(card_id);
    if E::collecting_marine_effects(state, owner) {
        for _ in 0..count {
            E::gain(state, owner, kind, amount, src, data);
        }
    } else {
        E::gain(state, owner, kind, amount * (count as i32), src, data);
    }
}

pub fn dispatch_icon_triggers(
    state: &mut GameState,
    p: u8,
    added: &[u8; Icon::COUNT],
    before: &[u8; Icon::COUNT],
    data: &GameData,
) {
    let mut new_mask = 0u16;
    for ic in Icon::ALL {
        if added[ic.idx()] > 0 && before[ic.idx()] == 0 {
            new_mask |= 1u16 << (ic.idx() as u32);
        }
    }

    let n_p = state.n_players();
    for step in 0..n_p {
        let owner = ((p as usize + step) % n_p) as u8;
        let zc = state.players[owner as usize].zoo_cards.clone();
        for card_id in zc {
            let num = data.card(card_id).card_num;
            let src = MarineEffectSource::Card(card_id);
            if state.is_marine() && is_marine_port(num) {
                match num {
                    208 => {
                        let n = added[Icon::Science.idx()] as i32;
                        if n > 0 {
                            E::gain(state, owner, ResourceKind::Money, 2 * n, src, data);
                        }
                    }
                    250 if owner == p => {
                        for _ in 0..added[Icon::Reptile.idx()] {
                            if !E::collect_marine_item(
                                state,
                                owner,
                                MarineEffectItem {
                                    source: src,
                                    op: MarineEffectOp::IconTrigger(card_id),
                                },
                            ) {
                                state.push(Frame::AbSun {
                                    player: owner,
                                    left: 2,
                                });
                            }
                        }
                    }
                    262 if owner == p => {
                        let mut amt = 0i32;
                        for ic in Icon::ZOO_ICONS {
                            if (new_mask & (1u16 << (ic.idx() as u32))) != 0 {
                                amt += 1;
                            }
                        }
                        if amt > 0 {
                            if E::collecting_marine_effects(state, owner) {
                                for _ in 0..amt {
                                    E::collect_marine_item(
                                        state,
                                        owner,
                                        MarineEffectItem {
                                            source: src,
                                            op: MarineEffectOp::IconTrigger(card_id),
                                        },
                                    );
                                }
                            } else {
                                E::gain(state, owner, ResourceKind::Appeal, amt, src, data);
                                E::gain(state, owner, ResourceKind::Money, 2 * amt, src, data);
                            }
                        }
                    }
                    266 => {
                        let n = added[Icon::SeaAnimal.idx()] as i32;
                        if n > 0 {
                            E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                        }
                    }
                    268 if owner == p => {
                        for _ in 0..added[Icon::Europe.idx()] {
                            if state.turn.is_some() {
                                E::after_finishing(state, Frame::MarineMark { player: p });
                            } else if E::has_markable_display_animal(state, data)
                                || E::collecting_marine_effects(state, owner)
                            {
                                state.push(Frame::MarineMark { player: p });
                            }
                        }
                    }
                    269 if owner == p => {
                        for _ in 0..added[Icon::Australia.idx()] {
                            if !E::collect_marine_item(
                                state,
                                owner,
                                MarineEffectItem {
                                    source: src,
                                    op: MarineEffectOp::IconTrigger(card_id),
                                },
                            ) {
                                state.push(Frame::MarineSponsorExpand { player: owner });
                            }
                        }
                    }
                    270 if owner == p => {
                        for _ in 0..added[Icon::SeaAnimal.idx()] {
                            if !E::collect_marine_item(
                                state,
                                owner,
                                MarineEffectItem {
                                    source: src,
                                    op: MarineEffectOp::IconTrigger(card_id),
                                },
                            ) {
                                state.push(Frame::MarineSponsorExpedition { player: owner });
                            }
                        }
                    }
                    275 => {
                        let n = added[Icon::Pet.idx()] as i32;
                        if n > 0 {
                            E::gain(state, owner, ResourceKind::Money, 2 * n, src, data);
                        }
                    }
                    _ => {}
                }
                continue;
            }

            // Non-PORT ICON_TRIGGERS
            match num {
                202 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Science.idx()],
                    ResourceKind::Reputation,
                    1,
                    data,
                ),
                204 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Science.idx()],
                    ResourceKind::Conservation,
                    1,
                    data,
                ),
                243 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Herbivore.idx()],
                    ResourceKind::Appeal,
                    2,
                    data,
                ),
                244 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Bird.idx()],
                    ResourceKind::Appeal,
                    2,
                    data,
                ),
                245 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Water.idx()],
                    ResourceKind::Appeal,
                    2,
                    data,
                ),
                246 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Rock.idx()],
                    ResourceKind::Appeal,
                    2,
                    data,
                ),
                247 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Primate.idx()],
                    ResourceKind::Appeal,
                    2,
                    data,
                ),
                248 => own_icon_gain(
                    state,
                    owner,
                    p,
                    card_id,
                    added[Icon::Primate.idx()],
                    ResourceKind::XToken,
                    1,
                    data,
                ),
                210 if owner == p => {
                    for _ in 0..added[Icon::Americas.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) {
                            run_free_build_trigger(state, owner, BuildingKind::Kiosk, 1, data);
                        }
                    }
                }
                211 if owner == p => {
                    for _ in 0..added[Icon::Europe.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) {
                            run_free_build_trigger(state, owner, BuildingKind::Enclosure, 1, data);
                        }
                    }
                }
                212 if owner == p => {
                    for _ in 0..added[Icon::Australia.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) && !state.players[owner as usize].hand.is_empty()
                        {
                            state.push(Frame::AbPouch {
                                player: owner,
                                left: 1,
                            });
                        }
                    }
                }
                213 if owner == p => {
                    for _ in 0..added[Icon::Asia.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) {
                            run_free_build_trigger(state, owner, BuildingKind::Pavilion, 1, data);
                        }
                    }
                }
                214 if owner == p => {
                    let n = added[Icon::Africa.idx()];
                    if state.is_marine() && state.turn.is_some() {
                        for _ in 0..n {
                            E::after_finishing(state, Frame::Clever { player: owner });
                        }
                    } else {
                        for _ in 0..n {
                            if !E::collect_marine_item(
                                state,
                                owner,
                                MarineEffectItem {
                                    source: src,
                                    op: MarineEffectOp::Clever,
                                },
                            ) {
                                state.push(Frame::Clever { player: owner });
                            }
                        }
                    }
                }
                249 if owner == p => {
                    for _ in 0..added[Icon::Bird.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) {
                            offer_pick_draw(state, owner, 2, 1);
                        }
                    }
                }
                252 if owner == p => {
                    for _ in 0..added[Icon::Predator.idx()] {
                        if !E::collect_marine_item(
                            state,
                            owner,
                            MarineEffectItem {
                                source: src,
                                op: MarineEffectOp::IconTrigger(card_id),
                            },
                        ) {
                            let preds = state.players[owner as usize].icons(data)
                                [Icon::Predator.idx()]
                                as usize;
                            E::run_hunter(state, owner, preds, data);
                        }
                    }
                }
                253 if owner == p && added[Icon::Herbivore.idx()] > 0 => {
                    let tokens = state.players[owner as usize]
                        .setdefault_card_token(card_id, CardTokenVal::Int(3));
                    if tokens > 0 {
                        if state.is_marine() {
                            let times = (added[Icon::Herbivore.idx()] as i32).min(tokens);
                            for _ in 0..times {
                                if !E::collect_marine_item(
                                    state,
                                    owner,
                                    MarineEffectItem {
                                        source: src,
                                        op: MarineEffectOp::OkapiStable,
                                    },
                                ) {
                                    run_marine_okapi(state, owner, data);
                                }
                            }
                        } else if has_okapi_playable(state, owner, data) {
                            state.push(Frame::OkapiStable { player: owner });
                        }
                    }
                }
                // Base-mode handlers for cards that are in PORT under Marine (208, 250, 262):
                208 => {
                    let n = added[Icon::Science.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 2 * n, src, data);
                    }
                }
                250 if owner == p => {
                    for _ in 0..added[Icon::Reptile.idx()] {
                        if !state.players[owner as usize].hand.is_empty() {
                            state.push(Frame::AbSun {
                                player: owner,
                                left: 2,
                            });
                        }
                    }
                }
                262 if owner == p => {
                    let mut amt = 0i32;
                    for ic in Icon::BASE_ZOO_ICONS {
                        if (new_mask & (1u16 << (ic.idx() as u32))) != 0 {
                            amt += 1;
                        }
                    }
                    if amt > 0 {
                        E::gain(state, owner, ResourceKind::Appeal, amt, src, data);
                        E::gain(state, owner, ResourceKind::Money, 2 * amt, src, data);
                    }
                }
                236 => {
                    let n = added[Icon::Primate.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                    }
                }
                237 => {
                    let n = added[Icon::Reptile.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                    }
                }
                238 => {
                    let n = added[Icon::Bird.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                    }
                }
                239 => {
                    let n = added[Icon::Predator.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                    }
                }
                240 => {
                    let n = added[Icon::Herbivore.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Money, 3 * n, src, data);
                    }
                }
                251 => {
                    let n = added[Icon::Bear.idx()] as i32;
                    if n > 0 {
                        E::gain(state, owner, ResourceKind::Appeal, 2 * n, src, data);
                    }
                }
                _ => {}
            }
        }
    }
}

// ---- Terrain build hook (#241 Hydrologist / #242 Geologist) -----------------

fn covered_next_to(
    zoo: &Zoo,
    cells_mask: u64,
    terrain: Terrain,
    uncovered_only: bool,
    data: &GameData,
) -> i32 {
    let bits = &data.map(zoo.map_id).bits;
    let raw_mask = match terrain {
        Terrain::Water => bits.water_mask,
        Terrain::Rock => bits.rock_mask,
        Terrain::Plain => bits.plain_mask,
    };
    let t_mask = if uncovered_only {
        match terrain {
            Terrain::Water => (raw_mask & !zoo.occ_mask) | zoo.tunnel_water_mask,
            _ => raw_mask & !zoo.occ_mask,
        }
    } else {
        raw_mask
    };
    let mut cnt = 0i32;
    let mut m = cells_mask;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        if (bits.nbr_mask[i] & t_mask) != 0 {
            cnt += 1;
        }
    }
    cnt
}

pub fn terrain_build_hook(state: &mut GameState, p: u8, cells_mask: u64, data: &GameData) {
    let uncovered_only = state.is_marine();
    let c241 = data.id_of("241").unwrap();
    let c242 = data.id_of("242").unwrap();
    if state.players[p as usize].has_card(c241) {
        let amt = covered_next_to(
            &state.players[p as usize].zoo,
            cells_mask,
            Terrain::Water,
            uncovered_only,
            data,
        );
        E::gain(
            state,
            p,
            ResourceKind::Money,
            amt,
            MarineEffectSource::Card(c241),
            data,
        );
    }
    if state.players[p as usize].has_card(c242) {
        let amt = covered_next_to(
            &state.players[p as usize].zoo,
            cells_mask,
            Terrain::Rock,
            uncovered_only,
            data,
        );
        E::gain(
            state,
            p,
            ResourceKind::Money,
            amt,
            MarineEffectSource::Card(c242),
            data,
        );
    }
}

// ---- Break income (`marine_sponsors.py:123-128` + `sponsor_effects.py:296-335`) ---

fn sponsorship_income(icons: &[u8; Icon::COUNT], ic: Icon) -> i32 {
    let n = icons[ic.idx()];
    if n >= 5 {
        9
    } else if n >= 3 {
        6
    } else if n >= 1 {
        3
    } else {
        0
    }
}

pub fn run_income(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    let src = MarineEffectSource::Static("income");
    match num {
        265 => {
            let opp_kiosks: i32 = state
                .players
                .iter()
                .filter(|q| q.idx != p)
                .map(|q| q.zoo.count(BuildingKind::Kiosk) as i32)
                .sum();
            E::gain(state, p, ResourceKind::Money, opp_kiosks, src, data);
        }
        274 => E::gain(state, p, ResourceKind::Appeal, 1, src, data),
        201 => E::gain(state, p, ResourceKind::Card, 1, src, data),
        206 => E::gain(state, p, ResourceKind::Conservation, 1, src, data),
        209 => E::gain(state, p, ResourceKind::XToken, 1, src, data),
        220 => E::gain(state, p, ResourceKind::Money, 3, src, data),
        231 => {
            let amt = sponsorship_income(&state.players[p as usize].icons(data), Icon::Primate);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        232 => {
            let amt = sponsorship_income(&state.players[p as usize].icons(data), Icon::Reptile);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        233 => {
            let amt = sponsorship_income(&state.players[p as usize].icons(data), Icon::Bird);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        234 => {
            let amt = sponsorship_income(&state.players[p as usize].icons(data), Icon::Predator);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        235 => {
            let amt = sponsorship_income(&state.players[p as usize].icons(data), Icon::Herbivore);
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        257 => {
            let zoo = &state.players[p as usize].zoo;
            if let Some(ent) = zoo.buildings.iter().find(|b| b.name == card_id) {
                let adj = zoo.adjacent_building_ids(&data.map(zoo.map_id).bits, ent.id);
                let cnt = adj
                    .iter()
                    .filter(|&&oid| {
                        let b = zoo.buildings[oid as usize];
                        !(b.kind == BuildingKind::Enclosure && !b.occupied)
                    })
                    .count() as i32;
                E::gain(state, p, ResourceKind::Money, 2 * cnt, src, data);
            }
        }
        281 => {
            let amt = state.players[p as usize].appeal / 10;
            E::gain(state, p, ResourceKind::Money, amt, src, data);
        }
        _ => {}
    }
}

// ---- Endgame scoring (`marine_sponsors.py:130-162` + `sponsor_effects.py:360-468`) --

pub fn score_endgame_card(state: &mut GameState, seat: usize, card_id: CardId, data: &GameData) {
    let num = data.card(card_id).card_num;
    let player = &state.players[seat];
    let icons = player.icons(data);
    let bits = &data.map(player.zoo.map_id).bits;

    let mut d_app = 0i32;
    let mut d_cons = 0i32;
    let is_marine = state.is_marine();

    if is_marine && is_marine_port(num) {
        match num {
            208 | 261 => {
                let distinct = Icon::ANIMAL_ICONS
                    .iter()
                    .filter(|&&ic| icons[ic.idx()] > 0)
                    .count();
                d_cons += i32::from(distinct >= 5);
            }
            225 | 226 => {
                let all5 = Icon::CONTINENTS.iter().all(|&ic| icons[ic.idx()] > 0);
                d_cons += i32::from(all5);
            }
            265 => {
                d_cons += i32::from(player.zoo.count(BuildingKind::Kiosk) >= 5);
            }
            267 => {
                let empty_plain = bits.plain_mask & !player.zoo.occ_mask;
                let cnt = player
                    .zoo
                    .buildings
                    .iter()
                    .filter(|b| {
                        b.kind == BuildingKind::Kiosk
                            && b.cells != 0
                            && (bits.nbr_mask[b.cells.trailing_zeros() as usize] & empty_plain)
                                .count_ones()
                                >= 3
                    })
                    .count() as i32;
                d_cons += cnt.min(3);
            }
            268 => d_cons += i32::from(player.donations >= 3),
            269 => {
                let pouched: usize = player.marine_pouches.iter().map(|(_, v)| v.len()).sum();
                d_app += ((pouched + player.tucked.len()) as i32).min(5);
            }
            271 => {
                let all_bonuses_covered = data
                    .map(player.zoo.map_id)
                    .cells
                    .iter()
                    .all(|c| c.bonus.is_none() || (player.zoo.occ_mask & c.id.bit()) != 0);
                d_cons += i32::from(all_bonuses_covered);
            }
            272 => {
                let border_buildable = bits.plain_mask & bits.border_mask;
                d_cons += i32::from((border_buildable & !player.zoo.occ_mask) == 0);
            }
            279 => {
                if let Some(tunnel) = player
                    .zoo
                    .buildings
                    .iter()
                    .find(|b| b.kind == BuildingKind::Tunnel)
                {
                    let adj = player.zoo.adjacent_building_ids(bits, tunnel.id);
                    let cnt = adj
                        .iter()
                        .filter(|&&oid| player.zoo.buildings[oid as usize].kind.is_aquarium())
                        .count();
                    d_app += match cnt {
                        0 => 0,
                        1 => 3,
                        _ => 5,
                    };
                }
            }
            280 => {
                d_app += if player.zoo.is_fully_covered(bits) {
                    5
                } else {
                    0
                };
            }
            _ => {}
        }
    } else {
        match num {
            // Official Base + Marine sponsor endgames (`sponsor_effects.py:468-485`)
            203 | 209 => d_cons += i32::from(player.universities.len() >= 3),
            210 => d_cons += i32::from(player.zoo.count(BuildingKind::Kiosk) >= 5),
            211 => {
                let cnt = player
                    .zoo
                    .buildings
                    .iter()
                    .filter(|b| {
                        b.kind == BuildingKind::Enclosure && b.capacity() == 1 && b.occupied
                    })
                    .count();
                d_cons += i32::from(cnt >= 5);
            }
            214 => d_app += player.xtokens,
            216 | 220 => d_cons += i32::from(player.reputation >= 9),
            217 => {
                d_app += if player.zoo.is_fully_covered(bits) {
                    5
                } else {
                    0
                };
            }
            219 => {
                let m = icons[Icon::Water.idx()].min(icons[Icon::Rock.idx()]) as i32;
                d_app += (2 * m).min(6);
            }
            221 => {
                let empty_border = bits.plain_mask & bits.border_mask & !player.zoo.occ_mask;
                d_cons += i32::from(empty_border == 0);
            }
            // Base-mode ENDGAME for cards that are in PORT under Marine (208, 225, 226, 261):
            208 | 261 => {
                let distinct = Icon::BASE_ANIMAL_CATEGORIES
                    .iter()
                    .filter(|&&ic| icons[ic.idx()] > 0)
                    .count();
                d_cons += i32::from(distinct >= 5);
            }
            225 | 226 => {
                let all5 = Icon::CONTINENTS.iter().all(|&ic| icons[ic.idx()] > 0);
                d_cons += i32::from(all5);
            }
            // Non-PORT ENDGAME
            201 => {
                let n = icons[Icon::Science.idx()];
                d_cons += if n >= 6 {
                    2
                } else if n >= 3 {
                    1
                } else {
                    0
                };
            }
            215 | 218 => d_cons += i32::from(player.projects_supported() >= 5),
            241 => {
                d_cons += i32::from(terrain_counts(state, &player.zoo, Terrain::Water, data).1 == 0)
            }
            242 => {
                d_cons += i32::from(terrain_counts(state, &player.zoo, Terrain::Rock, data).1 == 0)
            }
            243 => d_cons += i32::from(icons[Icon::Herbivore.idx()] >= 6),
            244 => d_cons += i32::from(icons[Icon::Bird.idx()] >= 6),
            245 => d_cons += i32::from(icons[Icon::Water.idx()] >= 6),
            246 => d_cons += i32::from(icons[Icon::Rock.idx()] >= 6),
            247 => d_cons += i32::from(icons[Icon::Primate.idx()] >= 6),
            251 => {
                let n = icons[Icon::Bear.idx()];
                d_cons += if n >= 6 {
                    2
                } else if n >= 3 {
                    1
                } else {
                    0
                };
            }
            257 => {
                d_app += if player.zoo.is_fully_covered(bits) {
                    5
                } else {
                    0
                };
            }
            258 => d_cons += terrain_counts(state, &player.zoo, Terrain::Water, data).1 / 2,
            259 => d_cons += terrain_counts(state, &player.zoo, Terrain::Rock, data).1 / 2,
            260 => {
                d_cons += empty_components_conservation(&player.zoo, data);
            }
            264 => d_cons += bonus_spaces(&player.zoo, data).1 / 2,
            _ => {}
        }
    }

    state.players[seat].appeal += d_app;
    state.players[seat].conservation += d_cons;
}

// ---- Choice & auto handlers for Marine sponsors (`marine_sponsors.py:164-336`) --

pub fn waza_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::WazaKindChoice(kind) = *option else {
        panic!("bad option {option:?} for MarineSponsorWaza");
    };
    state.players[p as usize].set_card_token(data.special.c227, CardTokenVal::Waza(kind));
    E::search_deck(
        state,
        p,
        |cid| match kind {
            WazaKind::Small => data.card(cid).is_small,
            WazaKind::Large => data.card(cid).is_large,
        },
        true,
    );
}

pub fn base_waza_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::WazaKindChoice(kind) = *option else {
        panic!("bad option {option:?} for WazaKind");
    };
    state.players[p as usize].set_card_token(data.special.c227, CardTokenVal::Waza(kind));
    E::reveal_until(state, p, |cid| match kind {
        WazaKind::Small => data.card(cid).is_small,
        WazaKind::Large => data.card(cid).is_large,
    });
}

pub fn donate_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    if matches!(option, ActionKey::Donate) {
        association::commit_donation(state, frame.player(), 0, false, data);
    }
}

pub fn expedition_options(state: &GameState, p: u8, data: &GameData) -> Vec<ActionKey> {
    let mut out = vec![ActionKey::Skip, ActionKey::Dive];
    for &cid in &state.players[p as usize].zoo_cards {
        if data.card(cid).is_person_sponsor {
            out.push(ActionKey::DiscardPerson(cid));
        }
    }
    out
}

pub fn expedition_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    match *option {
        ActionKey::Dive => {
            let mut revealed = Vec::with_capacity(3);
            for _ in 0..3 {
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
        ActionKey::DiscardPerson(cid) => {
            let pl = &mut state.players[p as usize];
            let pos = pl.zoo_cards.iter().position(|&c| c == cid).unwrap();
            pl.zoo_cards.remove(pos);
            state.discard.push(cid);
            let pouched = pl.pop_pouch_cards(cid);
            state.discard.extend_from_slice(&pouched);
            pl.remove_card_token(cid);
            if !pouched.is_empty() {
                crate::public_events::mark_hidden_reveal(state);
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::PouchRelease {
                        player: p,
                        source: cid,
                        cards: pouched.to_vec(),
                    }
                });
            }
            E::gain(
                state,
                p,
                ResourceKind::Conservation,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::Skip => {}
        _ => panic!("bad option {option:?} for MarineSponsorExpedition"),
    }
}

pub fn expand_options(state: &GameState, p: u8, data: &GameData) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let build2 = E::is_upgraded(state, p, ActionKind::Build);
    let any_terrain = player.has_card(data.special.c219);
    let mut out = vec![ActionKey::Skip];
    for (bid, cell) in
        player
            .zoo
            .expand_enclosure_options(data.map(player.zoo.map_id), build2, any_terrain)
    {
        out.push(ActionKey::ExpandEnclosure(bid, cell));
    }
    out
}

pub fn expand_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    let ActionKey::ExpandEnclosure(bid, cell) = *option else {
        return;
    };
    let mid = state.map_id_for(p);
    state.players[p as usize]
        .zoo
        .expand_enclosure(&data.map(mid).bits, bid, cell);
    E::apply_outdoor_area(state, p, bid, data);
    let occupied = state.players[p as usize].zoo.buildings[bid as usize].occupied;
    let bonus = data.map(mid).cells[cell.index()].bonus;
    let bonuses: SmallVec<[_; 1]> = bonus.into_iter().collect();
    let c269 = data.special.c269;
    E::with_marine_collector(state, p, false, data, |st| {
        terrain_build_hook(st, p, cell.bit(), data);
        E::coverage_rewards(st, p, &bonuses, 1, cell.bit(), true, data);
        if occupied {
            E::gain(
                st,
                p,
                ResourceKind::Appeal,
                2,
                MarineEffectSource::Card(c269),
                data,
            );
        }
    });
}

pub fn lift_options(state: &GameState, p: u8, selected: &[BldgId]) -> Vec<ActionKey> {
    let mut out = vec![ActionKey::Skip];
    if !selected.is_empty() {
        out.push(ActionKey::RelocateSelected);
    }
    if selected.len() < 3 {
        for b in &state.players[p as usize].zoo.buildings {
            if b.cells != 0 && !selected.contains(&b.id) {
                out.push(ActionKey::Lift(b.cells));
            }
        }
    }
    out
}

pub fn lift_apply(state: &mut GameState, option: &ActionKey) {
    if let ActionKey::Lift(mask) = *option {
        let first_cell = mask.trailing_zeros() as usize;
        let p = state.stack.last().unwrap().player();
        let bid = state.players[p as usize].zoo.cell_owner[first_cell];
        if let Some(Frame::MarineReconstructLift {
            ref mut selected, ..
        }) = state.stack.last_mut()
        {
            selected.push(bid);
        }
        return;
    }
    let frame = state.stack.pop().unwrap();
    let Frame::MarineReconstructLift {
        player: p,
        selected,
    } = frame
    else {
        unreachable!()
    };
    if matches!(option, ActionKey::RelocateSelected) {
        state.push(Frame::MarineReconstructPlace {
            player: p,
            selected,
            placements: SmallVec::new(),
        });
    }
}

pub fn relocate_options(
    state: &GameState,
    p: u8,
    selected: &[BldgId],
    placements: &[(BldgId, u64)],
    data: &GameData,
) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let p_mid = player.zoo.map_id;
    let mut zoo = Zoo::new_with_map(p_mid);
    for b in &player.zoo.buildings {
        if b.cells == 0 {
            continue;
        }
        if !selected.contains(&b.id) {
            zoo.place(
                data.map(p_mid),
                b.kind,
                b.size,
                b.cells,
                CardId::NONE,
            );
        } else if let Some(&(_, new_mask)) = placements.iter().find(|&&(id, _)| id == b.id) {
            zoo.place(
                data.map(p_mid),
                b.kind,
                b.size,
                new_mask,
                CardId::NONE,
            );
        }
    }
    let mut out = vec![ActionKey::CancelRelocation];
    let build2 = E::is_upgraded(state, p, ActionKind::Build);
    let any_terrain = player.has_card(data.special.c219);
    for &bid in selected {
        if placements.iter().any(|&(id, _)| id == bid) {
            continue;
        }
        let b = player.zoo.buildings[bid as usize];
        let spots = if matches!(b.kind, BuildingKind::Unique | BuildingKind::Tunnel) {
            sponsors_act::building_spots_on_zoo(&zoo, player, b.name, data).unwrap_or_default()
        } else {
            zoo.legal_placements(
                data.map(p_mid),
                b.kind,
                b.size,
                build2,
                0,
                u8::from(b.kind.is_aquarium()),
                0,
                true,
                any_terrain,
                false,
            )
        };
        for mask in spots {
            out.push(ActionKey::RelocateBuilding(bid, mask));
        }
    }
    out
}

pub fn relocate_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    if matches!(option, ActionKey::CancelRelocation) {
        state.stack.pop();
        return;
    }
    let ActionKey::RelocateBuilding(bid, mask) = *option else {
        panic!("bad option {option:?} for MarineReconstructPlace");
    };
    let done = {
        let Frame::MarineReconstructPlace {
            ref selected,
            ref mut placements,
            ..
        } = *state.stack.last_mut().unwrap()
        else {
            unreachable!()
        };
        placements.push((bid, mask));
        placements.len() >= selected.len()
    };
    if !done {
        return;
    }
    let frame = state.stack.pop().unwrap();
    let Frame::MarineReconstructPlace {
        player: p,
        placements,
        ..
    } = frame
    else {
        unreachable!()
    };
    let mid = state.map_id_for(p);
    let newly_covered = state.players[p as usize]
        .zoo
        .relocate_buildings(&data.map(mid).bits, &placements);
    let nb = state.players[p as usize].zoo.buildings.len();
    for bid in 0..nb {
        E::apply_outdoor_area(state, p, bid as BldgId, data);
    }
    E::coverage_rewards(state, p, &[], 1, newly_covered, false, data);
}

pub fn pets_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let ActionKey::TakeCard(cid) = *option else {
        panic!("bad option {option:?} for MarineSponsorPets");
    };
    let pos = state.discard.iter().position(|&c| c == cid).unwrap();
    state.discard.remove(pos);
    E::to_hand(state, frame.player(), cid, true);
}

pub fn ab_pouch_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let (p, pop_now) = {
        let Frame::AbPouch {
            player,
            ref mut left,
        } = *state.stack.last_mut().unwrap()
        else {
            unreachable!()
        };
        *left -= 1;
        let hand_len = state.players[player as usize].hand.len();
        let pop_now = matches!(option, ActionKey::Done) || *left <= 0 || hand_len <= 1;
        (player, pop_now)
    };
    if pop_now {
        state.stack.pop();
    }
    if let ActionKey::TuckOne(cid) = *option {
        let hand = &mut state.players[p as usize].hand;
        let pos = hand.iter().position(|&c| c == cid).unwrap();
        hand.remove(pos);
        state.players[p as usize].tucked.push(cid);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PouchTuck {
                player: p,
                source: None,
                count: 1,
            }
        });
        E::gain(
            state,
            p,
            ResourceKind::Appeal,
            T::POUCH_APPEAL,
            MarineEffectSource::Static("gain"),
            data,
        );
    }
}
