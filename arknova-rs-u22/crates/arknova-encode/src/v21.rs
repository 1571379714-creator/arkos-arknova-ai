//! Arkos 2.2 Universal native `enc_v21u` (`max_seats = 4`) feature encoder & 3-slab `fp16` packing.
//!
//! Design & Safety Guarantees:
//! - ZERO edits to `v17.rs` -> native `Arkos 1.9 Universal 600M` (`v18 max_seats=4`) stays `max|d_logit| == 0.0` bit-identical.
//! - Exact Step-0 2P Graft Bijection: on 2P states, `v20_global[70]`, `scalars_v21_delta[77]`,
//!   `action_slots[160]`, `pub_history_v2[130]`, `set_extras[24]`, `maps_dyn[0..2, 58, 23]`,
//!   `opt_slab`, and `priv_slab` are bit-for-bit identical to Arkos 2.2 2P (`wt-a22-int`), while
//!   `u4p_extra[200]` and seats `2..4` are strictly `0.0` (`0` bytes).
//! - 100% Zero Private-Info Leakage across 2P / 3P / 4P × Base / Marine / Draft / NoDraft / Peaceful.
//! - RT-84 Multi-Opponent Symmetry on `priv_slab`: when `privileged == true`, rows with `n_players == 2`
//!   carry verbatim `wt-a22-int` privileged features (`0.00e+00` Step-0 2P `V_world` drift), and rows
//!   with `n_players >= 3` are deterministically zeroed (`0` / `0.0`) with NO `Err` on mixed batches!

use crate::public_history::{encode_pub_history_v2_pair, opp_primary_idx, PUB_HISTORY_V2_DIM};
use crate::v17::{
    self, count_present_set_slots, count_present_set_slots_for_seat, EncodeConfig,
    PackedOneOptions, PackedStateBuffers,
};
use crate::vocab as V;
use arknova_core::actions::animals;
use arknova_core::data::{AccommodationKind, GameData, Map0Def};
use arknova_core::effects as E;
use arknova_core::hex::{Building, DIRS};
use arknova_core::ids::{
    ActionKind, BonusTile, BuildingKind, CardId, CardType, CellId, MapId, PlacementBonus,
    ProjectCategory, ResourceKind, Terrain, TokenKind, University, MAX_PLAYERS,
};
use arknova_core::public_history::PublicHistoryTracker;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, BuildVerb, Frame, GameState, Player, ProjectSlotOwner};
use arknova_core::tables as T;
use rayon::prelude::*;
use std::sync::OnceLock;

pub const V21_VERSION: u32 = 21;
pub const V21U_MAX_SEATS: usize = MAX_PLAYERS; // 4

/// Base 4P v17/v18 scalar width (`815`).
pub const SCALARS_V18_DIM: usize = V::TOTAL_SCALARS_4P;
/// Native `v21` public delta scalar width (`77`).
pub const SCALARS_V21_DELTA_DIM: usize = 77;
/// Combined scalar prefix: `815` (4P v18) + `70` (v20_global) + `77` (v21 delta) = `962`.
pub const SCALARS_V21_DIM: usize = V::TOTAL_SCALARS_4P + V::V20_GLOBAL_DIM + SCALARS_V21_DELTA_DIM;
/// Explicit action-slot token tensor for `[me, opp_primary]`: `2 * 5 * 16 = 160`.
pub const ACTION_SLOTS_SEATS: usize = 2;
pub const ACTION_SLOTS_COUNT: usize = 5;
pub const ACTION_SLOT_FEAT_DIM: usize = 16;
pub const ACTION_SLOTS_V21_DIM: usize =
    ACTION_SLOTS_SEATS * ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM;
/// Extra opponent blocks `[opp_extra_0, opp_extra_1]` for 3P/4P: `2 * 100 = 200` (strictly `0.0` on 2P).
pub const U4P_EXTRA_SEATS: usize = 2;
pub const U4P_EXTRA_PER_SEAT: usize = 100;
pub const U4P_EXTRA_DIM: usize = U4P_EXTRA_SEATS * U4P_EXTRA_PER_SEAT;
/// Per-card packed extras: `18` (v20) + `6` (v21) = `24`.
pub const SET_EXTRA_V21: usize = V::SET_EXTRA_V20 + 6;
/// Per-cell dynamic map features (`u8`): `21` (v20) + `2` (v21) = `23`.
pub const MAP_DYN_V21: usize = V::MAP_DYN_V20 + 2;
/// Per-option numerical features (`fp16`): `34` (v20) + `8` (v21) = `42`.
pub const OPT_NUMBERS_V21: usize = V::OPT_NUMBERS_V20 + 8;

/// Fixed `fp16` header elements per state before `packed_set_extras`:
/// `scalars_v18[815] + v20_global[70] + scalars_v21_delta[77] + action_slots[160] + pub_history_v2[130] + u4p_extra[200] = 1452`.
pub const FP16_STATE_HEADER: usize =
    SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM + PUB_HISTORY_V2_DIM + U4P_EXTRA_DIM;

/// Fixed byte size of `maps_dyn` per state: `4 * 58 * 23 = 5336` bytes.
pub const INT_MAP_DYN_BYTES: usize = V21U_MAX_SEATS * V::N_CELLS * MAP_DYN_V21;
/// Coalesced `int_u8_slab` stride per state: `maps_dyn[5336] + packed_slot_kind[pack_len]`.
#[inline]
pub const fn int_u8_stride(pack_len: usize) -> usize {
    INT_MAP_DYN_BYTES + pack_len
}
/// Fixed `i16` header elements per state before `packed_card_ids`: `context[2] + maps_bid[4] = 6`.
pub const INT_I16_HEADER: usize = 2 + V21U_MAX_SEATS;
/// Canonical padding sentinel for `packed_slot_kind` in `int_u8_slab` (`12` for `max_seats=4`).
pub const PAD_SLOT_KIND: u8 = PACKED_SLOT_KIND_PAD_4P;
pub use crate::v17::PACKED_SLOT_KIND_PAD_4P;
/// Coalesced `int_i16_slab` stride per state: `context[2] + maps_bid[4] + packed_card_ids[pack_len]`.
#[inline]
pub const fn int_i16_stride(pack_len: usize) -> usize {
    INT_I16_HEADER + pack_len
}
/// Coalesced `opt_i16_slab` stride per option: `words[3] + cards[5] + packed_slots[5] = 13`.
pub const OPT_I16_STRIDE: usize = 13;
/// Coalesced `opt_u8_slab` stride per option: `cell_ids[5] + build_cat[1] = 6`.
pub const OPT_U8_STRIDE: usize = V::MAX_OPTION_CELLS + 1;
/// Coalesced `priv_fp16_slab` stride per state: `priv_positions[38] + priv_scalars[21] = 59`.
pub const PRIV_FP16_STRIDE: usize = V::PRIV_SLOTS + V::PRIV_SCALARS;

/// Compute total `u16` (`fp16`) elements per state row in `fp16_slab`.
#[inline]
pub const fn fp16_state_stride(pack_len: usize) -> usize {
    FP16_STATE_HEADER + pack_len * SET_EXTRA_V21
}

const ALL_BONUS_TILES: [BonusTile; 15] = [
    BonusTile::Money10,
    BonusTile::Xtoken3,
    BonusTile::Reputation2,
    BonusTile::University,
    BonusTile::PartnerZoo,
    BonusTile::Enclosure3,
    BonusTile::Cards3,
    BonusTile::Multiplier,
    BonusTile::Sponsor,
    BonusTile::IgnoreAnimalRequirements3,
    BonusTile::BaseProjectRequirementIcon1,
    BonusTile::ExtraShift1,
    BonusTile::Posturing3,
    BonusTile::Adaptation3,
    BonusTile::SnapAndHandLimit1,
];

/// Exact counter-clockwise relative seat order matching `v17.rs:161` & `encode.py:1039`:
/// `seats[offset] = (me_idx - offset) % n_p`.
#[inline]
fn seat_order_ccw(me_idx: usize, n_p: usize) -> [usize; MAX_PLAYERS] {
    let mut s = [0usize; MAX_PLAYERS];
    for (offset, dst) in s.iter_mut().take(n_p).enumerate() {
        *dst = (me_idx + n_p - offset) % n_p;
    }
    s
}

/// Ordered opponents `(opp_primary, extra_opps)` for `me_idx`:
/// - `2P`: `(1 - me_idx, [None, None])`
/// - `3P`: `(highest_vp_opp, [Some(other_opp), None])`
/// - `4P`: `(highest_vp_opp, [Some(second_vp_opp), Some(third_vp_opp)])`
///
/// Tiebreak is always smallest clockwise offset `(s + n_p - me_idx) % n_p`.
#[inline]
fn ordered_opponents(state: &GameState, me_idx: usize) -> (usize, [Option<usize>; U4P_EXTRA_SEATS]) {
    let n_p = state.n_players().min(MAX_PLAYERS);
    if n_p <= 2 {
        return (1 - me_idx.min(1), [None, None]);
    }
    let primary = opp_primary_idx(state, me_idx);
    let mut rem = [(0usize, i32::MIN, 0usize); 3];
    let mut n_rem = 0usize;
    for off in 1..n_p {
        let s = (me_idx + off) % n_p;
        if s == primary {
            continue;
        }
        rem[n_rem] = (s, state.players[s].victory_points(), off);
        n_rem += 1;
    }
    if n_rem == 2 && (rem[1].1 > rem[0].1 || (rem[1].1 == rem[0].1 && rem[1].2 < rem[0].2)) {
        rem.swap(0, 1);
    }
    let mut extras = [None; U4P_EXTRA_SEATS];
    for i in 0..n_rem.min(U4P_EXTRA_SEATS) {
        extras[i] = Some(rem[i].0);
    }
    (primary, extras)
}

/// Pure-Rust IEEE-754 binary32 (`f32`) -> binary16 (`u16` bits) round-to-nearest-even converter.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        if val.is_nan() {
            return 0;
        }
        return if val.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_m = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_m & 1) != 0) {
            half_m + 1
        } else {
            half_m
        };
        return sign | (rounded as u16);
    }
    let round_bit = mant & 0x1FFF;
    let mut h_mant = (mant >> 13) as u16;
    let mut h_exp = new_exp as u16;
    if round_bit > 0x1000 || (round_bit == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7BFF;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

/// Convert IEEE-754 binary16 (`u16` bits) back to `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn div_f32(num: i32, den: i32) -> f32 {
    (num as f32) / (den as f32)
}

#[inline]
fn phase_bucket_id(frame: &Frame) -> usize {
    match frame {
        Frame::ActionDraft { .. } | Frame::DraftRound { .. } => 0,
        Frame::SetupKeep { .. } => 1,
        Frame::DiscardHand { .. } => 2,
        Frame::DiscardFinal { .. } => 3,
        _ => 4,
    }
}

static DIR_NBR_TABLE: OnceLock<[[[u8; 6]; V::N_CELLS]; 25]> = OnceLock::new();

#[inline]
fn dir_nbrs_for_map(map_id: MapId, data: &GameData) -> &'static [[u8; 6]; V::N_CELLS] {
    let tbl = DIR_NBR_TABLE.get_or_init(|| {
        let mut all = [[[CellId::INVALID; 6]; V::N_CELLS]; 25];
        for mid in MapId::ALL_25 {
            let mi = mid.oracle_onehot_idx();
            let bits = &data.map(mid).bits;
            for ci in 0..V::N_CELLS {
                let (q, r) = bits.coords[ci];
                for (d, &(dq, dr)) in DIRS.iter().enumerate() {
                    if let Some(nb) = bits.cell_of(q + dq, r + dr) {
                        all[mi][ci][d] = nb.0;
                    }
                }
            }
        }
        all
    });
    &tbl[map_id.oracle_onehot_idx()]
}

#[inline]
fn building_animal_cap(b: &Building) -> u8 {
    match b.kind {
        BuildingKind::Enclosure => b.capacity(),
        BuildingKind::PettingZoo => b.size,
        // Official rules & Marine Worlds exact rule: Reptile House capacity is 5 (`b.size`)!
        BuildingKind::ReptileHouse => b.size,
        BuildingKind::Aviary => b.size,
        BuildingKind::SmallAquarium => 2,
        BuildingKind::LargeAquarium => 5,
        BuildingKind::Tunnel => 2,
        _ => 0,
    }
}

#[inline]
fn building_used_and_rem(b: &Building) -> (u8, u8) {
    let cap = building_animal_cap(b);
    if cap == 0 {
        return (0, 0);
    }
    let used = match b.kind {
        BuildingKind::Enclosure => {
            if b.occupied {
                cap
            } else {
                0
            }
        }
        _ => b.used.min(cap),
    };
    (used, cap.saturating_sub(used))
}

/// Bit-exact port of `wt-a22-int` `write_project_v20_tiers` (9 floats at `set_extra[9..18]`).
#[inline]
fn write_project_v20_tiers(
    state: &GameState,
    cid: CardId,
    me_idx: usize,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), 9);
    out.fill(0.0);
    let slots = state.project_tokens_of(cid);
    let spec = data.card(cid).project.as_ref();
    for ti in 0..3 {
        let pos = (ti + 1) as u8;
        let exists = spec.is_some_and(|p| p.slots.iter().any(|s| s.position == pos));
        if !exists {
            continue;
        }
        match slots[ti] {
            Some(ProjectSlotOwner::Player(pl_i)) if pl_i as usize == me_idx => {
                out[ti * 3] = 1.0;
            }
            Some(ProjectSlotOwner::Player(_)) => {
                out[ti * 3 + 1] = 1.0;
            }
            Some(ProjectSlotOwner::Blocked) => {}
            None => {
                out[ti * 3 + 2] = 1.0;
            }
        }
    }
}

/// Bit-exact port of `wt-a22-int` `write_build_option_v20` (`19` floats at `opt_nums[15..34]`).
fn write_build_option_v20(
    state: &GameState,
    frame: &Frame,
    opt: &ActionKey,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), V::OPT_NUMBERS_V20 - V::OPTION_NUMBERS);
    out.fill(0.0);
    match *opt {
        ActionKey::University { uni, .. } if uni.is_animal() => {
            let aidx = (uni as usize).saturating_sub(3);
            if aidx < 6 {
                out[12 + aidx] = 1.0;
            }
            return;
        }
        ActionKey::ProjectSupport { extra_workers, .. } => {
            out[18] = (extra_workers as f32) / 3.0;
            return;
        }
        _ => {}
    }
    let fplayer = frame.player();
    let player = &state.players[fplayer as usize];
    let map_def = data.map(player.zoo.map_id);
    let bits = &map_def.bits;

    let (mask, cost, exclude_bid, is_relocate) = match *opt {
        ActionKey::Build {
            verb, cells: mask, ..
        } => {
            let cost = match verb {
                BuildVerb::Build => {
                    let base = T::BUILD_COST_PER_SPACE * (mask.count_ones() as i32);
                    if let Frame::ActBuild {
                        upgraded, variant, ..
                    } = *frame
                    {
                        if variant == 4 && !upgraded && !player.has_card(data.special.c219) {
                            let terr =
                                (mask & (bits.water_mask | bits.rock_mask)).count_ones() as i32;
                            base + 2 * terr
                        } else {
                            base
                        }
                    } else {
                        base
                    }
                }
                BuildVerb::BuildExtra => {
                    if matches!(*frame, Frame::ActBuild { upgraded: true, .. }) {
                        2
                    } else {
                        3
                    }
                }
                BuildVerb::Engineer | BuildVerb::Place => 0,
            };
            (mask, cost, None, false)
        }
        ActionKey::PlaceSponsor(mask) => (mask, 0, None, false),
        ActionKey::ExpandEnclosure(bid, cell) => (cell.bit(), 0, Some(bid), false),
        ActionKey::RelocateBuilding(bid, mask) => (mask, 0, Some(bid), true),
        _ => return,
    };
    if mask == 0 {
        return;
    }

    let base_occ = if is_relocate {
        let old_cells = exclude_bid
            .and_then(|bid| player.zoo.buildings.get(bid as usize))
            .map_or(0u64, |b| b.cells);
        player.zoo.occ_mask & !old_cells
    } else {
        player.zoo.occ_mask
    };
    let out_near = bits.neighbors_of_mask(mask) & !mask;
    let exposed_mask = (bits.all_mask & !base_occ) | player.zoo.tunnel_water_mask;

    out[0] = (cost as f32) / 20.0;
    out[1] = ((out_near & bits.rock_mask & exposed_mask).count_ones() as f32) / 3.0;
    out[2] = ((out_near & bits.water_mask & exposed_mask).count_ones() as f32) / 3.0;

    let mut money_val = 0u32;
    let mut xtok_cnt = 0u32;
    let mut rep_val = 0u32;
    let mut card_cnt = 0u32;
    let mut kiosk_cnt = 0u32;
    let mut other_cnt = 0u32;
    let mut m = mask;
    while m != 0 {
        let ci = m.trailing_zeros() as usize;
        m &= m - 1;
        if let Some(bonus) = map_def.cells[ci].bonus {
            match bonus {
                PlacementBonus::Money2 => money_val += 2,
                PlacementBonus::Money5 => money_val += 5,
                PlacementBonus::Money10 => money_val += 10,
                PlacementBonus::Xtoken => xtok_cnt += 1,
                PlacementBonus::Rep1 => rep_val += 1,
                PlacementBonus::Rep2 => rep_val += 2,
                PlacementBonus::Card => card_cnt += 1,
                PlacementBonus::Kiosk => kiosk_cnt += 1,
                _ => other_cnt += 1,
            }
        }
    }
    out[3] = (money_val as f32) / 10.0;
    out[4] = xtok_cnt as f32;
    out[5] = (rep_val as f32) / 2.0;
    out[6] = card_cnt as f32;
    out[7] = kiosk_cnt as f32;
    out[8] = (other_cnt as f32) / 2.0;

    let mut adj_occ = out_near & base_occ;
    let mut seen_bldg_mask = 0u64;
    let mut extra_bldg_cnt = 0u32;
    while adj_occ != 0 {
        let ci = adj_occ.trailing_zeros() as usize;
        adj_occ &= adj_occ - 1;
        let bid = player.zoo.cell_owner[ci];
        if bid == CellId::INVALID || exclude_bid == Some(bid) {
            continue;
        }
        if bid < 64 {
            seen_bldg_mask |= 1u64 << bid;
        } else {
            extra_bldg_cnt += 1;
        }
    }
    out[9] = ((seen_bldg_mask.count_ones() + extra_bldg_cnt) as f32) / 6.0;

    let free_after = bits.plain_mask & !(base_occ | mask);
    let prev_adj = if is_relocate {
        bits.neighbors_of_mask(base_occ)
    } else {
        player.zoo.occ_adj_mask
    };
    let newly_adj_free = (out_near & free_after & !prev_adj).count_ones() as i32;
    let consumed_cells = mask.count_ones() as i32;
    out[10] = ((newly_adj_free - consumed_cells) as f32) / 6.0;

    let mut pocket_score = 0.0f32;
    let mut adj_free = out_near & free_after;
    while adj_free != 0 {
        let ci = adj_free.trailing_zeros() as usize;
        adj_free &= adj_free - 1;
        let deg = (bits.nbr_mask[ci] & free_after).count_ones();
        if deg == 0 {
            pocket_score += 1.0;
        } else if deg == 1 {
            pocket_score += 0.5;
        }
    }
    out[11] = pocket_score / 3.0;
}

/// Purely public `V20_GLOBAL_DIM = 70` side-feature vector for `(me_idx, opp_primary)`.
/// Bit-exact to `wt-a22-int` on 2P; clean multi-player semantics on 3P/4P.
pub fn encode_v20_global_for(
    state: &GameState,
    me_idx: usize,
    opp_idx: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), V::V20_GLOBAL_DIM);
    out.fill(0.0);
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];

    for i in 0..4 {
        out[i] = (me.workers_out[i] as f32) / 2.0;
        out[4 + i] = (opp.workers_out[i] as f32) / 2.0;
    }

    let write_special = |pl: &Player, dst: &mut [f32]| {
        for b in &pl.zoo.buildings {
            if b.cells == 0 {
                continue;
            }
            let (slot, cap) = match b.kind {
                BuildingKind::PettingZoo => (0usize, 3.0f32),
                BuildingKind::ReptileHouse => (2usize, 5.0f32),
                BuildingKind::Aviary => (4usize, 5.0f32),
                _ => continue,
            };
            let (used, rem) = building_used_and_rem(b);
            dst[slot] = (used as f32) / cap;
            dst[slot + 1] = (rem as f32) / cap;
        }
    };
    write_special(me, &mut out[8..14]);
    write_special(opp, &mut out[14..20]);

    let write_mech = |pl: &Player, dst: &mut [f32]| {
        let pouch_cards: usize = pl.marine_pouches.iter().map(|(_, v)| v.len()).sum();
        dst[0] = (pl.tucked.len() as f32) / 10.0;
        dst[1] = (pouch_cards as f32) / 10.0;
        dst[2] = (pl.development_claims.count_ones() as f32) / 4.0;
        dst[3] = (pl.turns_taken as f32) / 40.0;
        dst[4] = (pl.camouflages.len() as f32) / 4.0;
    };
    write_mech(me, &mut out[20..25]);
    write_mech(opp, &mut out[25..30]);

    for (i, &uni) in University::ANIMAL.iter().enumerate() {
        out[30 + i] = f32::from(E::can_take_university(state, opp_idx as u8, uni, false));
    }

    out[36] = f32::from(state.final_card_discarded);
    out[37] = f32::from(state.break_by == Some(me_idx as u8));
    out[38] = f32::from(state.break_by.is_some_and(|b| b as usize != me_idx));
    out[39] = f32::from(state.break_by.is_none());

    for (i, &tile) in ALL_BONUS_TILES.iter().enumerate() {
        out[40 + i] = f32::from(if tile.is_held() {
            me.has_track_tile(tile)
        } else {
            me.has_claimed_tile(tile)
        });
        out[55 + i] = f32::from(if tile.is_held() {
            opp.has_track_tile(tile)
        } else {
            opp.has_claimed_tile(tile)
        });
    }
}

struct PlayerSpatialCache {
    empty_mask_by_size: [u8; 6],
    empty_near_rock: [u8; 5],
    empty_near_water: [u8; 5],
    kiosk_mask: u64,
    non_kiosk_bldg_mask: u64,
    incomplete_region_mask: u64,
    region_fill: [f32; 4],
    completed_regions: u8,
    ai_marker_count: u8,
    free_plain_cells: u8,
    est_break_income: i32,
    petting_rem: u8,
    reptile_rem: u8,
    aviary_rem: u8,
    small_aq_rem: u8,
    large_aq_rem: u8,
    tunnel_rem: u8,
    empty_encs: [(u8, u8, u8); 16],
    n_empty_encs: usize,
}

impl PlayerSpatialCache {
    fn build(player: &Player, data: &GameData) -> Self {
        let map_def = data.map(player.zoo.map_id);
        let bits = &map_def.bits;

        let mut c = Self {
            empty_mask_by_size: [0; 6],
            empty_near_rock: [0; 5],
            empty_near_water: [0; 5],
            kiosk_mask: 0,
            non_kiosk_bldg_mask: 0,
            incomplete_region_mask: 0,
            region_fill: [0.0; 4],
            completed_regions: 0,
            ai_marker_count: 0,
            free_plain_cells: (bits.plain_mask & !player.zoo.occ_mask).count_ones() as u8,
            est_break_income: 0,
            petting_rem: 0,
            reptile_rem: 0,
            aviary_rem: 0,
            small_aq_rem: 0,
            large_aq_rem: 0,
            tunnel_rem: 0,
            empty_encs: [(0, 0, 0); 16],
            n_empty_encs: 0,
        };

        for b in &player.zoo.buildings {
            if b.cells == 0 {
                continue;
            }
            if b.kind == BuildingKind::Kiosk {
                c.kiosk_mask |= b.cells;
            } else {
                c.non_kiosk_bldg_mask |= b.cells;
            }
            match b.kind {
                BuildingKind::Enclosure if !b.occupied => {
                    let sz = b.size.clamp(1, 5) as usize;
                    c.empty_mask_by_size[sz] = c.empty_mask_by_size[sz].saturating_add(1);
                    let r_cnt = player.zoo.adjacent_terrain(bits, b.cells, Terrain::Rock);
                    let w_cnt = player.zoo.adjacent_terrain(bits, b.cells, Terrain::Water);
                    if r_cnt > 0 {
                        c.empty_near_rock[sz - 1] = c.empty_near_rock[sz - 1].saturating_add(1);
                    }
                    if w_cnt > 0 {
                        c.empty_near_water[sz - 1] = c.empty_near_water[sz - 1].saturating_add(1);
                    }
                    if c.n_empty_encs < c.empty_encs.len() {
                        c.empty_encs[c.n_empty_encs] = (b.size, r_cnt, w_cnt);
                        c.n_empty_encs += 1;
                    }
                }
                BuildingKind::PettingZoo => {
                    c.petting_rem = c.petting_rem.saturating_add(3u8.saturating_sub(b.used));
                }
                BuildingKind::ReptileHouse => {
                    c.reptile_rem = c.reptile_rem.saturating_add(5u8.saturating_sub(b.used));
                }
                BuildingKind::Aviary => {
                    c.aviary_rem = c.aviary_rem.saturating_add(5u8.saturating_sub(b.used));
                }
                BuildingKind::SmallAquarium => {
                    c.small_aq_rem = c.small_aq_rem.saturating_add(2u8.saturating_sub(b.used));
                }
                BuildingKind::LargeAquarium => {
                    c.large_aq_rem = c.large_aq_rem.saturating_add(5u8.saturating_sub(b.used));
                }
                BuildingKind::Tunnel => {
                    c.tunnel_rem = c.tunnel_rem.saturating_add(2u8.saturating_sub(b.used));
                }
                _ => {}
            }
        }

        let mut reg_money = 0i32;
        for (ri, reg) in map_def.regions.iter().take(4).enumerate() {
            let tot = reg.cells_mask.count_ones().max(1);
            let cov = (player.zoo.occ_mask & reg.cells_mask).count_ones();
            c.region_fill[ri] = (cov as f32) / (tot as f32);
            if cov == tot {
                c.completed_regions += 1;
                for &rw in &reg.income {
                    if let Some((ResourceKind::Money, amt)) = rw.pure_gain() {
                        reg_money += amt;
                    }
                }
            } else {
                c.incomplete_region_mask |= reg.cells_mask & !player.zoo.occ_mask;
            }
        }
        if map_def.has_continent_areas {
            for (ci, &cmask) in map_def.continent_areas.iter().enumerate() {
                if cmask != 0 && (player.claimed_continents & (1u8 << ci)) == 0 {
                    c.incomplete_region_mask |= cmask & !player.zoo.occ_mask;
                }
            }
        }
        if map_def.ai_markers_mask != 0 {
            let mut cnt = (player.zoo.occ_mask & map_def.ai_markers_mask).count_ones() as u8;
            if player.universities.len() >= 2 {
                cnt += 1;
            }
            if player.workers >= 3 {
                cnt += 1;
            }
            c.ai_marker_count = cnt.min(4);
            c.incomplete_region_mask |= map_def.ai_markers_mask & !player.zoo.occ_mask;
        }

        let mut tok_money = 0i32;
        for (ti, &on_left) in player.tokens.iter().enumerate() {
            if !on_left {
                for &rw in &map_def.tokens[ti].1 {
                    if let Some((ResourceKind::Money, amt)) = rw.pure_gain() {
                        tok_money += amt;
                    }
                }
            }
        }
        let stored_money = (player.stored_cards.len() as i32) * 2;
        c.est_break_income = T::appeal_income(player.appeal)
            + player.zoo.kiosk_income(bits)
            + reg_money
            + tok_money
            + stored_money;
        c
    }

    #[inline]
    fn can_house_animal_fast(&self, player: &Player, cid: CardId, data: &GameData) -> bool {
        let card = data.card(cid);
        if card.card_type != CardType::Animal {
            return false;
        }
        for &acc in &card.accommodations {
            match acc.kind {
                AccommodationKind::PettingZoo if self.petting_rem > 0 => return true,
                AccommodationKind::ReptileHouse if self.reptile_rem >= acc.capacity => return true,
                AccommodationKind::Aviary if self.aviary_rem >= acc.capacity => return true,
                AccommodationKind::Aquarium
                    if (self.small_aq_rem + self.large_aq_rem + self.tunnel_rem)
                        >= acc.capacity =>
                {
                    return true;
                }
                _ => {}
            }
        }
        if let Some(req_sz) = card.standard_size {
            let need_rock = card.enc_rock;
            let need_water = card.enc_water;
            for &(sz, r_cnt, w_cnt) in self.empty_encs.iter().take(self.n_empty_encs) {
                if sz >= req_sz && r_cnt >= need_rock && w_cnt >= need_water {
                    return true;
                }
            }
        }
        if card.flock_size.is_some() {
            return !animals::housings(player, card, data).is_empty();
        }
        false
    }
}

#[derive(Copy, Clone, Default)]
struct UnhousedHandAnimal {
    req_size: u8,
    need_rock: u8,
    need_water: u8,
    accepts_petting: bool,
    accepts_reptile: bool,
    accepts_aviary: bool,
    accepts_aquarium: bool,
}

fn collect_unhoused_hand_animals(
    me: &Player,
    me_cache: &PlayerSpatialCache,
    data: &GameData,
    out: &mut [UnhousedHandAnimal; 12],
) -> usize {
    let mut n = 0usize;
    for &cid in me.hand.iter().take(24) {
        if cid.0 == 0 || n >= out.len() {
            continue;
        }
        let card = data.card(cid);
        if card.card_type != CardType::Animal || me_cache.can_house_animal_fast(me, cid, data) {
            continue;
        }
        let mut need = UnhousedHandAnimal {
            req_size: card.standard_size.unwrap_or(99),
            need_rock: card.enc_rock,
            need_water: card.enc_water,
            ..Default::default()
        };
        for &acc in &card.accommodations {
            match acc.kind {
                AccommodationKind::PettingZoo => need.accepts_petting = true,
                AccommodationKind::ReptileHouse => need.accepts_reptile = true,
                AccommodationKind::Aviary => need.accepts_aviary = true,
                AccommodationKind::Aquarium => need.accepts_aquarium = true,
            }
        }
        out[n] = need;
        n += 1;
    }
    n
}

#[inline]
fn raw_slot_idx(player: &Player, action: ActionKind) -> Option<usize> {
    player.slots.iter().position(|&a| a == action)
}

#[inline]
fn max_break_push_power(player: &Player, data: &GameData) -> i32 {
    if player.slots.is_empty() {
        return 0;
    }
    player
        .action_power(ActionKind::Cards, data)
        .max(player.action_power(ActionKind::Sponsors, data))
}

#[inline]
fn distinct_support_tags_count(player: &Player) -> usize {
    let mut seen: [&str; 8] = [""; 8];
    let mut cnt = 0usize;
    for (_, _, tag) in &player.support_history {
        let t = tag.as_str();
        if !seen[..cnt].contains(&t) && cnt < seen.len() {
            seen[cnt] = t;
            cnt += 1;
        }
    }
    cnt
}

fn can_support_any_project_public(state: &GameState, seat: usize, data: &GameData) -> bool {
    let pl = &state.players[seat];
    if pl.slots.is_empty() || pl.active_workers() == 0 {
        return false;
    }
    let assoc_pow = pl.action_power(ActionKind::Association, data) + pl.xtokens;
    if assoc_pow < 5 {
        return false;
    }
    for &cid in state.base_projects.iter().chain(state.projects.iter()) {
        let slots = state.project_tokens_of(cid);
        if let Some(proj) = data.card(cid).project.as_ref() {
            if slots
                .iter()
                .any(|s| matches!(s, Some(ProjectSlotOwner::Player(p)) if *p as usize == seat))
            {
                continue;
            }
            let metric_val = scoring::metric(state, seat, &proj.metric, data);
            for ps in &proj.slots {
                let ti = (ps.position as usize).saturating_sub(1);
                if ti < 3
                    && slots[ti].is_none()
                    && ps.min_required > 0
                    && metric_val >= ps.min_required
                {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn write_one_seat_action_slots(
    pl: &Player,
    is_me: bool,
    borrowed_act: Option<ActionKind>,
    data: &GameData,
    out80: &mut [f32],
) {
    debug_assert_eq!(out80.len(), ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM);
    out80.fill(0.0);
    let has_slots = !pl.slots.is_empty();
    for a in ActionKind::ALL {
        let base = a.idx() * ACTION_SLOT_FEAT_DIM;
        if has_slots {
            if let Some(slot_i) = raw_slot_idx(pl, a) {
                if slot_i < 5 {
                    out80[base + slot_i] = 1.0;
                }
            }
            out80[base + 5] = div_f32(pl.action_power(a, data), 5);
        }
        out80[base + 6] = f32::from(pl.is_upgraded(a));
        let var = (pl.action_variants[a.idx()] as usize).min(4);
        out80[base + 7 + var] = 1.0;
        let (mut v, mut c, mut m) = (0i32, 0i32, 0i32);
        for &tk in &pl.action_tokens[a.idx()] {
            match tk {
                TokenKind::Venom => v += 1,
                TokenKind::Constriction => c += 1,
                TokenKind::Multiplier => m += 1,
            }
        }
        out80[base + 12] = div_f32(v, 2);
        out80[base + 13] = div_f32(c, 2);
        out80[base + 14] = div_f32(m, 2);
        out80[base + 15] = f32::from(is_me && borrowed_act == Some(a));
    }
}

fn write_action_slots_v21(
    state: &GameState,
    me_idx: usize,
    opp_idx: usize,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), ACTION_SLOTS_V21_DIM);
    let borrowed_act = state.borrowed.map(|(a, _, _)| a);
    let (s0, s1) = out.split_at_mut(ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM);
    write_one_seat_action_slots(&state.players[me_idx], true, borrowed_act, data, s0);
    write_one_seat_action_slots(&state.players[opp_idx], false, None, data, s1);
}

#[allow(clippy::too_many_arguments)]
fn write_v21_scalar_extras(
    state: &GameState,
    frame: &Frame,
    me_idx: usize,
    opp_idx: usize,
    me_cache: &PlayerSpatialCache,
    opp_cache: &PlayerSpatialCache,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), SCALARS_V21_DELTA_DIM);
    out.fill(0.0);
    let n_p = state.n_players().min(MAX_PLAYERS);
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];

    if !me.slots.is_empty() {
        for a in ActionKind::ALL {
            if let Some(si) = raw_slot_idx(me, a) {
                out[a.idx()] = ((si + 1) as f32) / 5.0;
            }
        }
    }
    if !opp.slots.is_empty() {
        for a in ActionKind::ALL {
            if let Some(si) = raw_slot_idx(opp, a) {
                out[5 + a.idx()] = ((si + 1) as f32) / 5.0;
            }
        }
    }

    out[10] = match state.final_turns {
        Some(ft) => ((ft.clamp(0, 2) + 1) as f32) / 3.0,
        None => 0.0,
    };
    let bt = T::break_track(n_p);
    out[11] = ((bt - state.break_pos).max(0) as f32) / (bt as f32);
    out[12] = (me_cache.est_break_income as f32) / 40.0;
    out[13] = (opp_cache.est_break_income as f32) / 40.0;
    out[14] = (me.hand.len().saturating_sub(me.hand_limit()) as f32) / 5.0;
    out[15] = (opp.hand.len().saturating_sub(opp.hand_limit()) as f32) / 5.0;
    out[16] = (max_break_push_power(me, data) as f32) / 5.0;

    let mut max_opp_bp = max_break_push_power(opp, data);
    let mut any_opp_supp = can_support_any_project_public(state, opp_idx, data);
    if n_p > 2 {
        for s in 0..n_p {
            if s == me_idx || s == opp_idx {
                continue;
            }
            max_opp_bp = max_opp_bp.max(max_break_push_power(&state.players[s], data));
            any_opp_supp |= can_support_any_project_public(state, s, data);
        }
    }
    out[17] = (max_opp_bp as f32) / 5.0;
    // `opp` is already `opp_primary` = highest-VP opponent -> `me.vp - max_opp.vp`
    out[18] = ((me.victory_points() - opp.victory_points()) as f32) / 50.0;
    let me_endgame_cons: i32 = me
        .final_cards
        .iter()
        .map(|&cid| scoring::final_conservation_and_value(state, me_idx, cid, data).0)
        .sum();
    out[19] = (me_endgame_cons as f32) / 8.0;

    out[20] = f32::from(state.borrowed.is_some());
    if let Some(ref tc) = state.turn {
        out[21] = (tc.multiplier_left as f32) / 2.0;
        out[22] = (tc.base_strength as f32) / 5.0;
        out[23] = f32::from(tc.xtoken);
        out[24] = f32::from(tc.sponsors_income_bonus.is_some());
    }
    out[25] = f32::from(state.turn_flags.harbor_used);
    out[26] = f32::from(state.turn_flags.venom_unpaid);
    out[27] = f32::from(state.animal_university_taken);
    out[28] = f32::from(me.full_cover_scored);
    out[29] = f32::from(opp.full_cover_scored);
    out[30] = f32::from(me.aquarium_built);
    out[31] = f32::from(opp.aquarium_built);

    for i in 0..5 {
        out[32 + i] = (me_cache.empty_near_rock[i] as f32) / 3.0;
        out[37 + i] = (me_cache.empty_near_water[i] as f32) / 3.0;
        out[42 + i] = (opp_cache.empty_near_rock[i] as f32) / 3.0;
        out[47 + i] = (opp_cache.empty_near_water[i] as f32) / 3.0;
    }

    for (si, (pl, pc)) in [(me, me_cache), (opp, opp_cache)].iter().enumerate() {
        let base = 52 + si * 8;
        out[base..base + 4].copy_from_slice(&pc.region_fill);
        out[base + 4] = (pc.completed_regions as f32) / 4.0;
        out[base + 5] = (pc.ai_marker_count as f32) / 4.0;
        out[base + 6] = (distinct_support_tags_count(pl) as f32) / 5.0;
        out[base + 7] = (pc.free_plain_cells as f32) / (V::N_CELLS as f32);
    }

    let pid = phase_bucket_id(frame);
    out[68 + pid] = 1.0;
    out[73] = ((10 - me.conservation).max(0) as f32) / 10.0;
    out[74] = ((10 - opp.conservation).max(0) as f32) / 10.0;
    out[75] = f32::from(can_support_any_project_public(state, me_idx, data));
    out[76] = f32::from(any_opp_supp);
}

/// Write `u4p_extra[200]` (`2 * 100`) for remaining opponents in 3P/4P.
/// Strictly `0.0` for ALL `200` floats when `n_players == 2`, and strictly `0.0` for `[100..200]` on `3P`.
fn write_u4p_extra(
    state: &GameState,
    me_idx: usize,
    extra_opps: [Option<usize>; U4P_EXTRA_SEATS],
    caches: &[Option<PlayerSpatialCache>; MAX_PLAYERS],
    data: &GameData,
    out200: &mut [f32; U4P_EXTRA_DIM],
) {
    out200.fill(0.0);
    let me = &state.players[me_idx];
    let me_vp = me.victory_points();
    for (k, &opt_s) in extra_opps.iter().enumerate() {
        let Some(s_idx) = opt_s else {
            continue;
        };
        let dst = &mut out200[k * U4P_EXTRA_PER_SEAT..(k + 1) * U4P_EXTRA_PER_SEAT];
        let pl = &state.players[s_idx];
        let pc = caches[s_idx].as_ref().expect("seat cache populated");
        write_one_seat_action_slots(pl, false, None, data, &mut dst[0..80]);
        dst[80] = 1.0;
        dst[81] = ((me_vp - pl.victory_points()) as f32) / 50.0;
        dst[82] = (pc.est_break_income as f32) / 40.0;
        dst[83] = (pl.hand.len().saturating_sub(pl.hand_limit()) as f32) / 5.0;
        dst[84] = (max_break_push_power(pl, data) as f32) / 5.0;
        dst[85] = ((10 - pl.conservation).max(0) as f32) / 10.0;
        dst[86] = f32::from(can_support_any_project_public(state, s_idx, data));
        dst[87] = (pl.turns_taken as f32) / 40.0;
        dst[88] = f32::from(pl.full_cover_scored);
        dst[89] = f32::from(pl.aquarium_built);
        dst[90] = (pc.completed_regions as f32) / 4.0;
        dst[91] = (pc.free_plain_cells as f32) / (V::N_CELLS as f32);
        dst[92] = (distinct_support_tags_count(pl) as f32) / 5.0;
        let pouch_cards: usize = pl.marine_pouches.iter().map(|(_, v)| v.len()).sum();
        dst[93] = ((pl.tucked.len() + pouch_cards) as f32) / 10.0;
        for i in 0..4 {
            dst[94 + i] = (pl.workers_out[i] as f32) / 2.0;
        }
        dst[98] = f32::from(state.break_by == Some(s_idx as u8));
        dst[99] = match state.final_turns {
            Some(ft) => (ft.clamp(0, 4) as f32) / 4.0,
            None => 0.0,
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_v21_card_extras(
    state: &GameState,
    me_idx: usize,
    opp_idx: usize,
    me_cache: &PlayerSpatialCache,
    max_opp_rep_folders: usize,
    cid: CardId,
    slot_kind: u8,
    folder_idx: Option<usize>,
    data: &GameData,
    out6: &mut [f32; 6],
) {
    out6.fill(0.0);
    if cid.0 == 0 {
        return;
    }
    let n_p = state.n_players().min(MAX_PLAYERS);
    let me = &state.players[me_idx];
    let card = data.card(cid);

    match slot_kind {
        0 | 3 => {
            if card.card_type == CardType::Animal {
                let has_housing = me_cache.can_house_animal_fast(me, cid, data);
                let net_cost = animals::animal_cost(me, card, data);
                out6[0] = f32::from(has_housing);
                out6[1] = (net_cost as f32) / 30.0;
                out6[2] = f32::from(has_housing && net_cost <= me.money);
                if !has_housing {
                    out6[4] = (card.standard_size.unwrap_or(card.size) as f32) / 5.0;
                }
                out6[5] = 0.5 * f32::from(card.reef_dweller) + 0.5 * f32::from(card.wave);
            } else if card.card_type == CardType::Sponsor {
                out6[1] = (card.level as f32) / 6.0;
                out6[5] = 0.5 * f32::from(card.reef_dweller) + 0.5 * f32::from(card.wave);
            }
            if slot_kind == 3 {
                if let Some(fidx) = folder_idx {
                    out6[3] = f32::from(fidx < max_opp_rep_folders);
                }
            }
        }
        4 => {
            if let Some(ref proj) = card.project {
                let me_m = scoring::metric(state, me_idx, &proj.metric, data);
                let mut opp_m = scoring::metric(state, opp_idx, &proj.metric, data);
                if n_p > 2 {
                    for s in 0..n_p {
                        if s != me_idx && s != opp_idx {
                            opp_m = opp_m.max(scoring::metric(state, s, &proj.metric, data));
                        }
                    }
                }
                for ps in &proj.slots {
                    let ti = (ps.position as usize).saturating_sub(1);
                    if ti < 3 && ps.min_required > 0 {
                        out6[ti] = ((me_m - ps.min_required) as f32 / 5.0).clamp(-1.0, 1.0);
                        out6[3 + ti] = ((opp_m - ps.min_required) as f32 / 5.0).clamp(-1.0, 1.0);
                    }
                }
                if card.project_category == Some(ProjectCategory::Release) {
                    if let Some(tag) = card.project_icon {
                        let has_tag = |pl: &Player| {
                            pl.zoo_cards.iter().any(|&c| {
                                let cd = data.card(c);
                                cd.card_type == CardType::Animal
                                    && !pl.is_rescued(c)
                                    && cd.tags.contains(&tag)
                            })
                        };
                        let me_has = has_tag(me);
                        let opp_has = (0..n_p)
                            .filter(|&s| s != me_idx)
                            .any(|s| has_tag(&state.players[s]));
                        out6[0] = f32::from(me_has);
                        out6[3] = f32::from(opp_has);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Upgrade one seat's `maps_dyn_v18` (`58 * 13` u8) to `maps_dyn_v21` (`58 * 23` u8):
/// - `[0..13]`: verbatim v18 cell features
/// - `[13..21]`: v20 `rem_cap`, `used_cap`, 6 directional same-building neighbor flags
/// - `[21..23]`: v21 `frontier_mask`, `incomplete_region_mask`
#[inline]
fn write_map_dyn_v21_from_v18_seat(
    player: &Player,
    cache: &PlayerSpatialCache,
    v18_seat: &[u8],
    data: &GameData,
    dst_seat: &mut [u8],
) {
    debug_assert_eq!(v18_seat.len(), V::N_CELLS * V::CELL_FEATURES_V18);
    debug_assert_eq!(dst_seat.len(), V::N_CELLS * MAP_DYN_V21);

    let map_def = data.map(player.zoo.map_id);
    let bits = &map_def.bits;
    let dn = dir_nbrs_for_map(player.zoo.map_id, data);

    let free_plain = bits.plain_mask & !player.zoo.occ_mask;
    let frontier_mask = if player.zoo.occ_mask == 0 {
        free_plain & bits.border_mask
    } else {
        free_plain & player.zoo.occ_adj_mask
    };
    let inc_mask = cache.incomplete_region_mask;

    for ci in 0..V::N_CELLS {
        let s0 = ci * V::CELL_FEATURES_V18;
        let d0 = ci * MAP_DYN_V21;
        dst_seat[d0..d0 + V::CELL_FEATURES_V18]
            .copy_from_slice(&v18_seat[s0..s0 + V::CELL_FEATURES_V18]);
        // Zero v20/v21 suffix before building loop
        dst_seat[d0 + V::CELL_FEATURES_V18..d0 + MAP_DYN_V21].fill(0);
        let bit = 1u64 << ci;
        dst_seat[d0 + V::MAP_DYN_V20] = u8::from((frontier_mask & bit) != 0);
        dst_seat[d0 + V::MAP_DYN_V20 + 1] = u8::from((inc_mask & bit) != 0);
    }

    for b in &player.zoo.buildings {
        if b.cells == 0 {
            continue;
        }
        let (used_cap, rem_cap) = building_used_and_rem(b);
        let mut m = b.cells;
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            m &= m - 1;
            let row = ci * MAP_DYN_V21;
            dst_seat[row + V::CELL_FEATURES_V18] = rem_cap;
            dst_seat[row + V::CELL_FEATURES_V18 + 1] = used_cap;
            let nbrs = &dn[ci];
            for d in 0..6 {
                let nb = nbrs[d];
                if nb < V::N_CELLS as u8 && (b.cells & (1u64 << nb)) != 0 {
                    dst_seat[row + V::CELL_FEATURES_V18 + 2 + d] = 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_option_v21_extras(
    state: &GameState,
    frame: &Frame,
    me_idx: usize,
    me_cache: &PlayerSpatialCache,
    unhoused_hand: &[UnhousedHandAnimal],
    opt: &ActionKey,
    v20_cost_scaled: f32,
    data: &GameData,
    out8: &mut [f32; 8],
) {
    out8.fill(0.0);
    let me = &state.players[me_idx];
    let map_def = data.map(me.zoo.map_id);
    let bits = &map_def.bits;
    let bt = T::break_track(state.n_players());

    match *opt {
        ActionKey::Act { action, x, .. } => {
            if let Some(si) = raw_slot_idx(me, action) {
                out8[0] = (si as f32) / 4.0;
                out8[1] = (si as f32) / 4.0;
            }
            let base_pow = if me.slots.is_empty() {
                0
            } else {
                me.action_power(action, data)
            };
            let eff_pow = base_pow + x;
            let break_push = match action {
                ActionKind::Cards => 2,
                ActionKind::Sponsors => eff_pow,
                _ => 0,
            };
            out8[2] = (break_push as f32) / 5.0;
            out8[3] = f32::from(break_push > 0 && state.break_pos + break_push >= bt);
            out8[4] = (eff_pow as f32) / 6.0;
            out8[5] = ((me.xtokens - x).max(0) as f32) / 5.0;
            out8[6] = f32::from(me.is_upgraded(action));
            out8[7] = (me.action_variants[action.idx()] as f32) / 4.0;
        }
        ActionKey::XToken(action) => {
            if let Some(si) = raw_slot_idx(me, action) {
                out8[0] = (si as f32) / 4.0;
                out8[1] = (si as f32) / 4.0;
            }
            out8[5] = ((me.xtokens + 1).min(T::MAX_XTOKENS) as f32) / 5.0;
            out8[6] = f32::from(me.is_upgraded(action));
            out8[7] = (me.action_variants[action.idx()] as f32) / 4.0;
        }
        ActionKey::Upgrade(action) | ActionKey::Clever(action) | ActionKey::Multiplier(action) => {
            if !me.slots.is_empty() {
                if let Some(si) = raw_slot_idx(me, action) {
                    out8[0] = (si as f32) / 4.0;
                }
                out8[4] = (me.action_power(action, data) as f32) / 5.0;
            }
            out8[6] = f32::from(me.is_upgraded(action));
            out8[7] = (me.action_variants[action.idx()] as f32) / 4.0;
        }
        ActionKey::Build {
            verb,
            kind,
            size,
            cells: mask,
        } => {
            let _ = (verb, frame);
            write_build_v21_deltas(
                me,
                me_cache,
                unhoused_hand,
                map_def,
                bits,
                kind,
                size,
                mask,
                None,
                false,
                v20_cost_scaled * 20.0,
                out8,
            );
        }
        ActionKey::PlaceSponsor(mask) => {
            write_build_v21_deltas(
                me,
                me_cache,
                unhoused_hand,
                map_def,
                bits,
                BuildingKind::Unique,
                mask.count_ones() as u8,
                mask,
                None,
                false,
                0.0,
                out8,
            );
        }
        ActionKey::ExpandEnclosure(bid, cell) => {
            let old_sz = me.zoo.buildings.get(bid as usize).map_or(1, |b| b.size);
            write_build_v21_deltas(
                me,
                me_cache,
                unhoused_hand,
                map_def,
                bits,
                BuildingKind::Enclosure,
                old_sz.saturating_add(1),
                cell.bit(),
                Some(bid),
                false,
                0.0,
                out8,
            );
        }
        ActionKey::RelocateBuilding(bid, mask) => {
            let (kind, sz) = me
                .zoo
                .buildings
                .get(bid as usize)
                .map_or((BuildingKind::Enclosure, mask.count_ones() as u8), |b| {
                    (b.kind, b.size)
                });
            write_build_v21_deltas(
                me,
                me_cache,
                unhoused_hand,
                map_def,
                bits,
                kind,
                sz,
                mask,
                Some(bid),
                true,
                0.0,
                out8,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_build_v21_deltas(
    me: &Player,
    me_cache: &PlayerSpatialCache,
    unhoused_hand: &[UnhousedHandAnimal],
    map_def: &Map0Def,
    bits: &arknova_core::hex::Map0BitTables,
    kind: BuildingKind,
    size: u8,
    mask: u64,
    exclude_bid: Option<u8>,
    is_relocate: bool,
    cost_f: f32,
    out8: &mut [f32; 8],
) {
    if mask == 0 {
        return;
    }
    let base_occ = if is_relocate {
        let old_cells = exclude_bid
            .and_then(|bid| me.zoo.buildings.get(bid as usize))
            .map_or(0u64, |b| b.cells);
        me.zoo.occ_mask & !old_cells
    } else {
        me.zoo.occ_mask
    };
    let new_occ = base_occ | mask;
    let out_near = bits.neighbors_of_mask(mask) & !mask;

    let kiosk_delta = if kind == BuildingKind::Kiosk {
        let mut adj = out_near & me_cache.non_kiosk_bldg_mask & base_occ;
        let mut seen_bldg = 0u64;
        while adj != 0 {
            let ci = adj.trailing_zeros() as usize;
            adj &= adj - 1;
            let bid = me.zoo.cell_owner[ci];
            if bid != CellId::INVALID && exclude_bid != Some(bid) && bid < 64 {
                seen_bldg |= 1u64 << bid;
            }
        }
        seen_bldg.count_ones() as f32
    } else {
        (out_near & me_cache.kiosk_mask & base_occ).count_ones() as f32
    };
    out8[0] = kiosk_delta / 5.0;

    let mut completes_special = false;
    for reg in &map_def.regions {
        if (base_occ & reg.cells_mask) != reg.cells_mask
            && (new_occ & reg.cells_mask) == reg.cells_mask
        {
            completes_special = true;
            break;
        }
    }
    if !completes_special && map_def.has_continent_areas {
        for (ci, &cmask) in map_def.continent_areas.iter().enumerate() {
            if cmask != 0
                && (me.claimed_continents & (1u8 << ci)) == 0
                && (new_occ & cmask) == cmask
            {
                completes_special = true;
                break;
            }
        }
    }
    out8[1] = f32::from(completes_special);
    out8[2] = f32::from((mask & map_def.ai_markers_mask) != 0);
    out8[3] = f32::from(!me.full_cover_scored && (new_occ & bits.plain_mask) == bits.plain_mask);

    if !unhoused_hand.is_empty() {
        let exposed = (bits.all_mask & !base_occ) | me.zoo.tunnel_water_mask;
        let adj_rock = (out_near & bits.rock_mask & exposed).count_ones() as u8;
        let adj_water = (out_near & bits.water_mask & exposed).count_ones() as u8;
        let mut unlocked = 0u32;
        for need in unhoused_hand {
            let ok = match kind {
                BuildingKind::Enclosure => {
                    size >= need.req_size
                        && adj_rock >= need.need_rock
                        && adj_water >= need.need_water
                }
                BuildingKind::PettingZoo => need.accepts_petting,
                BuildingKind::ReptileHouse => need.accepts_reptile,
                BuildingKind::Aviary => need.accepts_aviary,
                BuildingKind::SmallAquarium
                | BuildingKind::LargeAquarium
                | BuildingKind::Tunnel => need.accepts_aquarium,
                _ => false,
            };
            if ok {
                unlocked += 1;
            }
        }
        out8[4] = (unlocked as f32) / 4.0;
    }

    if kind == BuildingKind::Enclosure {
        let sz = size.clamp(1, 5) as usize;
        out8[5] = f32::from(me_cache.empty_mask_by_size[sz] > 0);
    }
    out8[6] = ((me.money as f32) - cost_f).clamp(-10.0, 60.0) / 30.0;
    let prev_adj = if is_relocate {
        bits.neighbors_of_mask(base_occ)
    } else {
        me.zoo.occ_adj_mask
    };
    let newly_b2 = (out_near & bits.build2_mask & !new_occ & !prev_adj).count_ones();
    out8[7] = (newly_b2 as f32) / 5.0;
}

/// Complete coalesced 3-slab (+ segregated `priv_slab`) encoded batch for Arkos 2.2 Universal.
#[derive(Clone, Debug)]
pub struct EncodedBatchV21Slabs {
    pub batch_size: usize,
    pub pack_len: usize,
    pub total_options: usize,
    pub privileged: bool,

    // Slab 1 (Public fp16): [B, 1452 + 24 * pack_len] u16 (IEEE-754 f16 bits)
    pub fp16_slab: Vec<u16>,

    // Slab 2 (Public int):
    // - int_u8_slab:  [B, 5336 + pack_len] u8  = [maps_dyn(4*58*23) | packed_slot_kind(pack_len)]
    // - int_i16_slab: [B, 6 + pack_len]    i16 = [context(2) | maps_bid(4) | packed_card_ids(pack_len)]
    pub int_u8_slab: Vec<u8>,
    pub int_i16_slab: Vec<i16>,

    // Slab 3 (Public options):
    // - opt_fp16:     [M, 42] u16 (IEEE-754 f16 bits)
    // - opt_i16_slab: [M, 13] i16 = [words(3) | cards(5) | packed_slots(5)]
    // - opt_u8_slab:  [M, 6]  u8  = [cell_ids(5) | build_cat(1)]
    // - opt_counts:   [B]     i32
    // - opt_owner:    [M]     i32
    pub opt_fp16: Vec<u16>,
    pub opt_i16_slab: Vec<i16>,
    pub opt_u8_slab: Vec<u8>,
    pub opt_counts: Vec<i32>,
    pub opt_owner: Vec<i32>,

    // Segregated Slab 4 (Privileged critic ONLY — empty when `!privileged`;
    // when `privileged`, active on 2P rows and deterministically zeroed on 3P/4P rows!)
    // - priv_sets:      [B, 38] i16
    // - priv_fp16_slab: [B, 59] u16 = [priv_positions(38) | priv_scalars(21)]
    pub priv_sets: Vec<i16>,
    pub priv_fp16_slab: Vec<u16>,
}

#[derive(Copy, Clone)]
struct SendMutPtr<T>(*mut T);
impl<T> SendMutPtr<T> {
    #[inline]
    fn ptr(self) -> *mut T {
        self.0
    }
}
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

#[allow(clippy::too_many_arguments)]
fn encode_one_v21_slabs(
    bi: usize,
    state: &GameState,
    history: Option<&PublicHistoryTracker>,
    options: &[ActionKey],
    perspective_override: Option<usize>,
    pack_len: usize,
    privileged: bool,
    data: &GameData,
    fp16_row: &mut [u16],
    int_u8_row: &mut [u8],
    int_i16_row: &mut [i16],
    opt_fp16_rows: &mut [u16],
    opt_i16_rows: &mut [i16],
    opt_u8_rows: &mut [u8],
    opt_owner_rows: &mut [i32],
    priv_sets_row: Option<&mut [i16]>,
    priv_fp16_row: Option<&mut [u16]>,
) {
    let real_frame = state
        .stack
        .last()
        .expect("empty stack in encode_one_v21_slabs");
    let n_p = state.n_players().min(V21U_MAX_SEATS);
    let real_actor = real_frame.player() as usize;
    let me_idx = perspective_override.unwrap_or(real_actor);
    let synth_turn = perspective_override.is_some_and(|s| s != real_actor);
    let synth_frame = Frame::Turn {
        player: me_idx as u8,
    };
    let frame = if synth_turn { &synth_frame } else { real_frame };

    let (opp_idx, extra_opps) = ordered_opponents(state, me_idx);
    let seats_ccw = seat_order_ccw(me_idx, n_p);

    // RT-84 multi-opponent symmetry: privileged slots only active on 2P rows; deterministically
    // zeroed on 3P/4P rows (never returns Err on mixed 2P/3P/4P batches!).
    let row_priv = privileged && n_p == 2;

    let cfg_v18 = EncodeConfig {
        max_seats: V21U_MAX_SEATS,
        privileged: row_priv,
        compact_option_cells: true,
        omit_option_effects: true,
        v18_housing: true,
        euclid_rel_seat: false,
    };

    let (maps_dyn_row, slot_kind_row) = int_u8_row.split_at_mut(INT_MAP_DYN_BYTES);
    let (ctx_bid, card_ids_row) = int_i16_row.split_at_mut(2 + V21U_MAX_SEATS);
    let (ctx_row, bid_row) = ctx_bid.split_at_mut(2);

    let mut scalars_v18 = [0.0f32; V::TOTAL_SCALARS_4P];
    let mut maps_dyn_v18 = [0u8; V21U_MAX_SEATS * V::N_CELLS * V::CELL_FEATURES_V18];
    let mut set_extras_v18 = vec![0.0f32; pack_len * V::SET_EXTRA_V18];

    let m = if perspective_override.is_some() {
        0
    } else {
        options.len()
    };
    let mut opt_nums_v18 = vec![0.0f32; m * V::OPTION_NUMBERS];
    let mut opt_words_tmp = vec![0i16; m * 3];
    let mut opt_cards_tmp = vec![0i16; m * 5];
    let mut opt_cells_tmp = vec![V::N_CELLS as u8; m * V::MAX_OPTION_CELLS];
    let mut opt_pslots_tmp = vec![0i16; m * 5];
    let mut opt_bcat_tmp = vec![12u8; m];

    let mut priv_pos_f32 = [0.0f32; V::PRIV_SLOTS];
    let mut priv_sc_f32 = [0.0f32; V::PRIV_SCALARS];
    let mut priv_sets_dummy = [0i16; V::PRIV_SLOTS];

    if let Some(seat) = perspective_override {
        // Pre-zero / pre-pad trailing slots since single-item `encode_batch_packed_as_seats_into`
        // compacts to `p_this <= pack_len`.
        card_ids_row.fill(0);
        slot_kind_row.fill(PACKED_SLOT_KIND_PAD_4P);
        let ps_slice: &mut [i16] = if row_priv {
            priv_sets_row.unwrap_or(&mut priv_sets_dummy[..])
        } else {
            if let Some(ps) = priv_sets_row {
                ps.fill(0);
            }
            &mut priv_sets_dummy[..]
        };
        let mut sb = PackedStateBuffers {
            scalars: &mut scalars_v18,
            context: ctx_row,
            packed_card_ids: card_ids_row,
            packed_set_extras: &mut set_extras_v18,
            packed_slot_kind: slot_kind_row,
            maps_dyn: &mut maps_dyn_v18,
            maps_bid: bid_row,
            priv_sets: if row_priv { Some(ps_slice) } else { None },
            priv_positions: if row_priv {
                Some(&mut priv_pos_f32[..])
            } else {
                None
            },
            priv_scalars: if row_priv {
                Some(&mut priv_sc_f32[..])
            } else {
                None
            },
        };
        v17::encode_batch_packed_as_seats_into(&[(state, seat)], cfg_v18, data, &mut sb)
            .expect("single-state v17 as-seat encode must succeed");
    } else {
        let priv_out = if row_priv {
            if let Some(ps) = priv_sets_row {
                Some((ps, &mut priv_pos_f32[..], &mut priv_sc_f32[..]))
            } else {
                Some((
                    &mut priv_sets_dummy[..],
                    &mut priv_pos_f32[..],
                    &mut priv_sc_f32[..],
                ))
            }
        } else {
            if let Some(ps) = priv_sets_row {
                ps.fill(0);
            }
            None
        };

        let opt_out = if m > 0 {
            Some(PackedOneOptions {
                batch_idx: bi,
                options,
                words: &mut opt_words_tmp,
                cards: &mut opt_cards_tmp,
                numbers: &mut opt_nums_v18,
                cell_ids: &mut opt_cells_tmp,
                packed_slots: &mut opt_pslots_tmp,
                build_cat: &mut opt_bcat_tmp,
                owner: opt_owner_rows,
            })
        } else {
            None
        };

        v17::encode_one_packed_into(
            state,
            pack_len,
            cfg_v18,
            data,
            &mut scalars_v18,
            ctx_row,
            card_ids_row,
            &mut set_extras_v18,
            slot_kind_row,
            &mut maps_dyn_v18,
            bid_row,
            priv_out,
            opt_out,
        );
    }

    // Build spatial caches once for all active seats `0..n_p`
    let mut caches: [Option<PlayerSpatialCache>; MAX_PLAYERS] = [None, None, None, None];
    for s in 0..n_p {
        caches[s] = Some(PlayerSpatialCache::build(&state.players[s], data));
    }
    let me_cache = caches[me_idx].as_ref().unwrap();
    let opp_cache = caches[opp_idx].as_ref().unwrap();
    let me = &state.players[me_idx];

    // 1. scalars_v18[815] -> fp16_row[0..815]
    for (i, &x) in scalars_v18.iter().enumerate() {
        fp16_row[i] = f32_to_f16_bits(x);
    }
    // 2. v20_global[70] -> fp16_row[815..885]
    let mut v20_glob = [0.0f32; V::V20_GLOBAL_DIM];
    encode_v20_global_for(state, me_idx, opp_idx, &mut v20_glob);
    let off_v20 = SCALARS_V18_DIM;
    for (i, &x) in v20_glob.iter().enumerate() {
        fp16_row[off_v20 + i] = f32_to_f16_bits(x);
    }
    // 3. scalars_v21_delta[77] -> fp16_row[885..962]
    let mut v21_sc_ext = [0.0f32; SCALARS_V21_DELTA_DIM];
    write_v21_scalar_extras(
        state,
        frame,
        me_idx,
        opp_idx,
        me_cache,
        opp_cache,
        data,
        &mut v21_sc_ext,
    );
    let off_v21 = off_v20 + V::V20_GLOBAL_DIM;
    for (i, &x) in v21_sc_ext.iter().enumerate() {
        fp16_row[off_v21 + i] = f32_to_f16_bits(x);
    }

    // 4. action_slots[160] -> fp16_row[962..1122]
    let mut act_slots = [0.0f32; ACTION_SLOTS_V21_DIM];
    write_action_slots_v21(state, me_idx, opp_idx, data, &mut act_slots);
    let off_as = SCALARS_V21_DIM;
    for (i, &x) in act_slots.iter().enumerate() {
        fp16_row[off_as + i] = f32_to_f16_bits(x);
    }

    // 5. pub_history_v2[130] -> fp16_row[1122..1252]
    let mut ph2 = [0.0f32; PUB_HISTORY_V2_DIM];
    if let Some(hist) = history {
        encode_pub_history_v2_pair(hist, me_idx, opp_idx, state, &mut ph2);
    }
    let off_ph = off_as + ACTION_SLOTS_V21_DIM;
    for (i, &x) in ph2.iter().enumerate() {
        fp16_row[off_ph + i] = f32_to_f16_bits(x);
    }

    // 6. u4p_extra[200] -> fp16_row[1252..1452] (strictly 0.0 on 2P!)
    let mut u4p_ext = [0.0f32; U4P_EXTRA_DIM];
    if n_p > 2 {
        write_u4p_extra(state, me_idx, extra_opps, &caches, data, &mut u4p_ext);
    }
    let off_u4p = off_ph + PUB_HISTORY_V2_DIM;
    for (i, &x) in u4p_ext.iter().enumerate() {
        fp16_row[off_u4p + i] = f32_to_f16_bits(x);
    }

    // 7. packed_set_extras_v21[pack_len * 24] -> fp16_row[1452..]
    let display_hidden = matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. });
    let mut max_opp_rep_folders = T::reputation_folders(state.players[opp_idx].reputation);
    if n_p > 2 {
        for s in 0..n_p {
            if s != me_idx && s != opp_idx {
                max_opp_rep_folders =
                    max_opp_rep_folders.max(T::reputation_folders(state.players[s].reputation));
            }
        }
    }
    let mut disp_folders = [(CardId::NONE, 0usize); T::DISPLAY_SIZE];
    let mut n_disp = 0usize;
    if !display_hidden {
        for (fi, slot) in state.display.iter().enumerate() {
            if let Some(cid) = *slot {
                disp_folders[n_disp] = (cid, fi);
                n_disp += 1;
            }
        }
    }
    let mut disp_cursor = 0usize;
    let off_se = FP16_STATE_HEADER;
    for p in 0..pack_len {
        let sk = slot_kind_row[p];
        let src_row = &set_extras_v18[p * V::SET_EXTRA_V18..(p + 1) * V::SET_EXTRA_V18];
        let dst_row = &mut fp16_row[off_se + p * SET_EXTRA_V21..off_se + (p + 1) * SET_EXTRA_V21];
        if sk == PACKED_SLOT_KIND_PAD_4P || card_ids_row[p] <= 0 {
            dst_row.fill(0);
            continue;
        }
        // [0..9]: v18 set_extras
        for k in 0..V::SET_EXTRA_V18 {
            dst_row[k] = f32_to_f16_bits(src_row[k]);
        }
        let cid = CardId(card_ids_row[p] as u16);
        // [9..18]: v20 project tiers (only populated on sk == 4)
        if sk == 4 {
            let mut p9 = [0.0f32; 9];
            write_project_v20_tiers(state, cid, me_idx, data, &mut p9);
            for k in 0..9 {
                dst_row[V::SET_EXTRA_V18 + k] = f32_to_f16_bits(p9[k]);
            }
        } else {
            for k in 0..9 {
                dst_row[V::SET_EXTRA_V18 + k] = 0;
            }
        }
        // [18..24]: v21 card extras
        let folder_idx = if sk == 3 {
            let mut found = None;
            while disp_cursor < n_disp {
                if disp_folders[disp_cursor].0 == cid {
                    found = Some(disp_folders[disp_cursor].1);
                    disp_cursor += 1;
                    break;
                }
                disp_cursor += 1;
            }
            found
        } else {
            None
        };
        let mut ext6 = [0.0f32; 6];
        write_v21_card_extras(
            state,
            me_idx,
            opp_idx,
            me_cache,
            max_opp_rep_folders,
            cid,
            sk,
            folder_idx,
            data,
            &mut ext6,
        );
        for k in 0..6 {
            dst_row[V::SET_EXTRA_V20 + k] = f32_to_f16_bits(ext6[k]);
        }
    }

    // 8. maps_dyn_v21[4, 58, 23] u8 in exact `seat_order_ccw` matching `v17.rs`!
    let s18 = V::N_CELLS * V::CELL_FEATURES_V18;
    let s21 = V::N_CELLS * MAP_DYN_V21;
    for r in 0..n_p {
        let seat = seats_ccw[r];
        write_map_dyn_v21_from_v18_seat(
            &state.players[seat],
            caches[seat].as_ref().unwrap(),
            &maps_dyn_v18[r * s18..(r + 1) * s18],
            data,
            &mut maps_dyn_row[r * s21..(r + 1) * s21],
        );
    }
    for r in n_p..V21U_MAX_SEATS {
        maps_dyn_row[r * s21..(r + 1) * s21].fill(0);
    }

    // 9. Options: coalesce opt_fp16[M, 42], opt_i16_slab[M, 13], opt_u8_slab[M, 6]
    if m > 0 {
        let mut unhoused_buf = [UnhousedHandAnimal::default(); 12];
        let has_build_opt = options.iter().any(|o| {
            matches!(
                o,
                ActionKey::Build { .. }
                    | ActionKey::PlaceSponsor(_)
                    | ActionKey::ExpandEnclosure(_, _)
                    | ActionKey::RelocateBuilding(_, _)
            )
        });
        let n_unhoused = if has_build_opt {
            collect_unhoused_hand_animals(me, me_cache, data, &mut unhoused_buf)
        } else {
            0
        };
        let unhoused_sl = &unhoused_buf[..n_unhoused];
        for (oi, opt) in options.iter().enumerate() {
            let src_n = &opt_nums_v18[oi * V::OPTION_NUMBERS..(oi + 1) * V::OPTION_NUMBERS];
            let dst_n = &mut opt_fp16_rows[oi * OPT_NUMBERS_V21..(oi + 1) * OPT_NUMBERS_V21];
            // [0..15]: v18 option_numbers
            for k in 0..V::OPTION_NUMBERS {
                dst_n[k] = f32_to_f16_bits(src_n[k]);
            }
            // [15..34]: v20 option extensions
            let mut v20_19 = [0.0f32; V::OPT_NUMBERS_V20 - V::OPTION_NUMBERS];
            write_build_option_v20(state, frame, opt, data, &mut v20_19);
            for k in 0..v20_19.len() {
                dst_n[V::OPTION_NUMBERS + k] = f32_to_f16_bits(v20_19[k]);
            }
            // [34..42]: v21 option extras
            let mut ext8 = [0.0f32; 8];
            write_option_v21_extras(
                state,
                frame,
                me_idx,
                me_cache,
                unhoused_sl,
                opt,
                v20_19[0],
                data,
                &mut ext8,
            );
            for k in 0..8 {
                dst_n[V::OPT_NUMBERS_V20 + k] = f32_to_f16_bits(ext8[k]);
            }

            let i16_dst = &mut opt_i16_rows[oi * OPT_I16_STRIDE..(oi + 1) * OPT_I16_STRIDE];
            i16_dst[0..3].copy_from_slice(&opt_words_tmp[oi * 3..(oi + 1) * 3]);
            i16_dst[3..8].copy_from_slice(&opt_cards_tmp[oi * 5..(oi + 1) * 5]);
            i16_dst[8..13].copy_from_slice(&opt_pslots_tmp[oi * 5..(oi + 1) * 5]);

            let u8_dst = &mut opt_u8_rows[oi * OPT_U8_STRIDE..(oi + 1) * OPT_U8_STRIDE];
            u8_dst[0..5].copy_from_slice(&opt_cells_tmp[oi * 5..(oi + 1) * 5]);
            u8_dst[5] = opt_bcat_tmp[oi];
        }
    }

    // 10. Segregated priv_fp16_slab[59] (active on 2P when privileged, zeroed on 3P/4P!)
    if privileged {
        if let Some(pfp) = priv_fp16_row {
            if row_priv {
                for (i, &x) in priv_pos_f32.iter().enumerate() {
                    pfp[i] = f32_to_f16_bits(x);
                }
                for (i, &x) in priv_sc_f32.iter().enumerate() {
                    pfp[V::PRIV_SLOTS + i] = f32_to_f16_bits(x);
                }
            } else {
                pfp.fill(0);
            }
        }
    }
}

/// Parallel zero-copy batch encoder producing the 3 public slabs + segregated `priv_slab`.
pub fn encode_batch_v21_slabs(
    items: &[(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])],
    privileged: bool,
    pack_len_override: Option<usize>,
    data: &GameData,
) -> EncodedBatchV21Slabs {
    encode_batch_v21_slabs_with_seats(items, None, privileged, pack_len_override, data)
}

/// Parallel state-only batch encoder with explicit per-row perspective seat (`2P/3P/4P` multiseat bootstrap).
pub fn encode_batch_v21_slabs_as_seats(
    items: &[(&GameState, Option<&PublicHistoryTracker>, usize)],
    privileged: bool,
    pack_len_override: Option<usize>,
    data: &GameData,
) -> EncodedBatchV21Slabs {
    let empty: [ActionKey; 0] = [];
    let raw: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = items
        .iter()
        .map(|&(st, hist, _)| (st, hist, &empty[..]))
        .collect();
    let seats: Vec<usize> = items.iter().map(|&(_, _, s)| s).collect();
    encode_batch_v21_slabs_with_seats(&raw, Some(&seats), privileged, pack_len_override, data)
}

fn encode_batch_v21_slabs_with_seats(
    items: &[(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])],
    as_seats: Option<&[usize]>,
    privileged: bool,
    pack_len_override: Option<usize>,
    data: &GameData,
) -> EncodedBatchV21Slabs {
    let b = items.len();
    let mut max_present = 1usize;
    let mut offsets = Vec::with_capacity(b + 1);
    let mut opt_counts = Vec::with_capacity(b);
    let mut total_options = 0usize;
    offsets.push(0usize);
    for (bi, &(st, _, opts)) in items.iter().enumerate() {
        let p = match as_seats {
            Some(seats) => count_present_set_slots_for_seat(st, seats[bi]),
            None => count_present_set_slots(st),
        };
        if p > max_present {
            max_present = p;
        }
        let m = if as_seats.is_some() { 0 } else { opts.len() };
        opt_counts.push(m as i32);
        total_options += m;
        offsets.push(total_options);
    }
    let pack_len = pack_len_override
        .map(|pl| pl.max(max_present))
        .unwrap_or_else(|| {
            let a = max_present.div_ceil(16) * 16;
            a.clamp(16, V::N_SET_SLOTS_4P)
        });

    let fp16_stride = fp16_state_stride(pack_len);
    let u8_stride = int_u8_stride(pack_len);
    let i16_stride = int_i16_stride(pack_len);

    let mut fp16_slab = vec![0u16; b * fp16_stride];
    let mut int_u8_slab = vec![0u8; b * u8_stride];
    let mut int_i16_slab = vec![0i16; b * i16_stride];

    let mut opt_fp16 = vec![0u16; total_options * OPT_NUMBERS_V21];
    let mut opt_i16_slab = vec![0i16; total_options * OPT_I16_STRIDE];
    let mut opt_u8_slab = vec![0u8; total_options * OPT_U8_STRIDE];
    let mut opt_owner = vec![0i32; total_options];

    let mut priv_sets = if privileged {
        vec![0i16; b * V::PRIV_SLOTS]
    } else {
        Vec::new()
    };
    let mut priv_fp16_slab = if privileged {
        vec![0u16; b * PRIV_FP16_STRIDE]
    } else {
        Vec::new()
    };

    if b < 16 {
        for bi in 0..b {
            let (st, hist, opts) = items[bi];
            let seat_ov = as_seats.map(|s| s[bi]);
            let o0 = offsets[bi];
            let o1 = offsets[bi + 1];
            let (ps_opt, pfp_opt) = if privileged {
                (
                    Some(&mut priv_sets[bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS]),
                    Some(&mut priv_fp16_slab[bi * PRIV_FP16_STRIDE..(bi + 1) * PRIV_FP16_STRIDE]),
                )
            } else {
                (None, None)
            };
            encode_one_v21_slabs(
                bi,
                st,
                hist,
                opts,
                seat_ov,
                pack_len,
                privileged,
                data,
                &mut fp16_slab[bi * fp16_stride..(bi + 1) * fp16_stride],
                &mut int_u8_slab[bi * u8_stride..(bi + 1) * u8_stride],
                &mut int_i16_slab[bi * i16_stride..(bi + 1) * i16_stride],
                &mut opt_fp16[o0 * OPT_NUMBERS_V21..o1 * OPT_NUMBERS_V21],
                &mut opt_i16_slab[o0 * OPT_I16_STRIDE..o1 * OPT_I16_STRIDE],
                &mut opt_u8_slab[o0 * OPT_U8_STRIDE..o1 * OPT_U8_STRIDE],
                &mut opt_owner[o0..o1],
                ps_opt,
                pfp_opt,
            );
        }
    } else {
        let p_fp16 = SendMutPtr(fp16_slab.as_mut_ptr());
        let p_u8 = SendMutPtr(int_u8_slab.as_mut_ptr());
        let p_i16 = SendMutPtr(int_i16_slab.as_mut_ptr());
        let p_ofp16 = SendMutPtr(opt_fp16.as_mut_ptr());
        let p_oi16 = SendMutPtr(opt_i16_slab.as_mut_ptr());
        let p_ou8 = SendMutPtr(opt_u8_slab.as_mut_ptr());
        let p_oown = SendMutPtr(opt_owner.as_mut_ptr());
        let p_ps = SendMutPtr(priv_sets.as_mut_ptr());
        let p_pfp = SendMutPtr(priv_fp16_slab.as_mut_ptr());

        (0..b).into_par_iter().for_each(|bi| {
            let (st, hist, opts) = items[bi];
            let seat_ov = as_seats.map(|s| s[bi]);
            let o0 = offsets[bi];
            let o1 = offsets[bi + 1];
            let m = o1 - o0;
            unsafe {
                let fp16_row =
                    std::slice::from_raw_parts_mut(p_fp16.ptr().add(bi * fp16_stride), fp16_stride);
                let u8_row =
                    std::slice::from_raw_parts_mut(p_u8.ptr().add(bi * u8_stride), u8_stride);
                let i16_row =
                    std::slice::from_raw_parts_mut(p_i16.ptr().add(bi * i16_stride), i16_stride);
                let ofp16_row = std::slice::from_raw_parts_mut(
                    p_ofp16.ptr().add(o0 * OPT_NUMBERS_V21),
                    m * OPT_NUMBERS_V21,
                );
                let oi16_row = std::slice::from_raw_parts_mut(
                    p_oi16.ptr().add(o0 * OPT_I16_STRIDE),
                    m * OPT_I16_STRIDE,
                );
                let ou8_row = std::slice::from_raw_parts_mut(
                    p_ou8.ptr().add(o0 * OPT_U8_STRIDE),
                    m * OPT_U8_STRIDE,
                );
                let oown_row = std::slice::from_raw_parts_mut(p_oown.ptr().add(o0), m);
                let (ps_opt, pfp_opt) = if privileged {
                    (
                        Some(std::slice::from_raw_parts_mut(
                            p_ps.ptr().add(bi * V::PRIV_SLOTS),
                            V::PRIV_SLOTS,
                        )),
                        Some(std::slice::from_raw_parts_mut(
                            p_pfp.ptr().add(bi * PRIV_FP16_STRIDE),
                            PRIV_FP16_STRIDE,
                        )),
                    )
                } else {
                    (None, None)
                };
                encode_one_v21_slabs(
                    bi, st, hist, opts, seat_ov, pack_len, privileged, data, fp16_row, u8_row,
                    i16_row, ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
                );
            }
        });
    }

    EncodedBatchV21Slabs {
        batch_size: b,
        pack_len,
        total_options,
        privileged,
        fp16_slab,
        int_u8_slab,
        int_i16_slab,
        opt_fp16,
        opt_i16_slab,
        opt_u8_slab,
        opt_counts,
        opt_owner,
        priv_sets,
        priv_fp16_slab,
    }
}

/// Caller-owned flat mutable slices for zero-allocation `enc_v21u` state encoding.
pub struct PackedV21StateBuffers<'a> {
    pub fp16_slab: &'a mut [u16],
    pub int_u8_slab: &'a mut [u8],
    pub int_i16_slab: &'a mut [i16],
    pub priv_sets: Option<&'a mut [i16]>,
    pub priv_fp16_slab: Option<&'a mut [u16]>,
}

/// Caller-owned flat mutable slices for zero-allocation `enc_v21u` option encoding.
pub struct PackedV21OptionBuffers<'a> {
    pub opt_fp16: &'a mut [u16],
    pub opt_i16_slab: &'a mut [i16],
    pub opt_u8_slab: &'a mut [u8],
    pub opt_counts: &'a mut [i32],
    pub opt_owner: &'a mut [i32],
}

/// Dimensions returned by `encode_batch_v21_slabs_into`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedV21IntoMeta {
    pub batch_size: usize,
    pub pack_len: usize,
    pub total_options: usize,
    pub privileged: bool,
}

/// Zero-allocation batch `v21u` 3-slab encoder writing tightly packed `(B, pack_len)` rows directly
/// into caller-owned flat pinned staging buffers.
///
/// Strictly idempotent on `Err(...)`: validates ALL slice capacities BEFORE modifying any output byte.
/// When `!privileged`, `priv_sets` / `priv_fp16_slab` are NEVER read or written (zero-leak CB-3).
pub fn encode_batch_v21_slabs_into(
    items: &[(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])],
    privileged: bool,
    pack_len_override: Option<usize>,
    data: &GameData,
    state_bufs: &mut PackedV21StateBuffers<'_>,
    mut opt_bufs: Option<&mut PackedV21OptionBuffers<'_>>,
) -> Result<EncodedV21IntoMeta, String> {
    let b = items.len();
    let mut max_present = 1usize;
    let mut offsets = Vec::with_capacity(b + 1);
    let mut total_options = 0usize;
    let include_opts = opt_bufs.is_some();
    offsets.push(0usize);
    for &(st, _, opts) in items {
        let p = count_present_set_slots(st);
        if p > max_present {
            max_present = p;
        }
        let m = if include_opts { opts.len() } else { 0 };
        total_options += m;
        offsets.push(total_options);
    }
    let pack_len = pack_len_override
        .map(|pl| pl.max(max_present))
        .unwrap_or_else(|| {
            let a = max_present.div_ceil(16) * 16;
            a.clamp(16, V::N_SET_SLOTS_4P)
        });

    let fp16_stride = fp16_state_stride(pack_len);
    let u8_stride = int_u8_stride(pack_len);
    let i16_stride = int_i16_stride(pack_len);

    // 1. Validate ALL buffer capacities upfront before mutating any byte (idempotent overflow).
    let need_fp16 = b * fp16_stride;
    if state_bufs.fp16_slab.len() < need_fp16 {
        return Err(format!(
            "v21 state buffer overflow: fp16_slab need {} (B={}, pack_len={}), cap={}",
            need_fp16,
            b,
            pack_len,
            state_bufs.fp16_slab.len()
        ));
    }
    let need_u8 = b * u8_stride;
    if state_bufs.int_u8_slab.len() < need_u8 {
        return Err(format!(
            "v21 state buffer overflow: int_u8_slab need {} (B={}, pack_len={}), cap={}",
            need_u8,
            b,
            pack_len,
            state_bufs.int_u8_slab.len()
        ));
    }
    let need_i16 = b * i16_stride;
    if state_bufs.int_i16_slab.len() < need_i16 {
        return Err(format!(
            "v21 state buffer overflow: int_i16_slab need {} (B={}, pack_len={}), cap={}",
            need_i16,
            b,
            pack_len,
            state_bufs.int_i16_slab.len()
        ));
    }
    if privileged {
        let need_ps = b * V::PRIV_SLOTS;
        let ps_len = state_bufs.priv_sets.as_ref().map_or(0, |s| s.len());
        if ps_len < need_ps {
            return Err(format!(
                "v21 priv_sets buffer overflow: need {} (B={}), cap={}",
                need_ps, b, ps_len
            ));
        }
        let need_pfp = b * PRIV_FP16_STRIDE;
        let pfp_len = state_bufs.priv_fp16_slab.as_ref().map_or(0, |s| s.len());
        if pfp_len < need_pfp {
            return Err(format!(
                "v21 priv_fp16_slab buffer overflow: need {} (B={}), cap={}",
                need_pfp, b, pfp_len
            ));
        }
    }
    if let Some(ref ob) = opt_bufs {
        if ob.opt_counts.len() < b {
            return Err(format!(
                "v21 option counts buffer overflow: B={}, cap={}",
                b,
                ob.opt_counts.len()
            ));
        }
        let cap_fp16 = ob.opt_fp16.len() / OPT_NUMBERS_V21;
        let cap_i16 = ob.opt_i16_slab.len() / OPT_I16_STRIDE;
        let cap_u8 = ob.opt_u8_slab.len() / OPT_U8_STRIDE;
        let cap_own = ob.opt_owner.len();
        let min_opt_cap = cap_fp16.min(cap_i16).min(cap_u8).min(cap_own);
        if total_options > min_opt_cap {
            return Err(format!(
                "v21 option buffer overflow: M={} > cap={} (B={})",
                total_options, min_opt_cap, b
            ));
        }
    }

    let empty_opts: [ActionKey; 0] = [];
    if b < 16 {
        for bi in 0..b {
            let (st, hist, raw_opts) = items[bi];
            let opts = if include_opts { raw_opts } else { &empty_opts[..] };
            let o0 = offsets[bi];
            let o1 = offsets[bi + 1];
            let fp16_row = &mut state_bufs.fp16_slab[bi * fp16_stride..(bi + 1) * fp16_stride];
            let u8_row = &mut state_bufs.int_u8_slab[bi * u8_stride..(bi + 1) * u8_stride];
            let i16_row = &mut state_bufs.int_i16_slab[bi * i16_stride..(bi + 1) * i16_stride];
            fp16_row.fill(0);
            u8_row.fill(0);
            i16_row.fill(0);
            let (ps_opt, pfp_opt) = if privileged {
                let ps = &mut state_bufs
                    .priv_sets
                    .as_deref_mut()
                    .expect("validated")[bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS];
                let pfp = &mut state_bufs
                    .priv_fp16_slab
                    .as_deref_mut()
                    .expect("validated")[bi * PRIV_FP16_STRIDE..(bi + 1) * PRIV_FP16_STRIDE];
                ps.fill(0);
                pfp.fill(0);
                (Some(ps), Some(pfp))
            } else {
                (None, None)
            };
            if let Some(ref mut ob) = opt_bufs {
                ob.opt_counts[bi] = (o1 - o0) as i32;
                let ofp16_row = &mut ob.opt_fp16[o0 * OPT_NUMBERS_V21..o1 * OPT_NUMBERS_V21];
                let oi16_row = &mut ob.opt_i16_slab[o0 * OPT_I16_STRIDE..o1 * OPT_I16_STRIDE];
                let ou8_row = &mut ob.opt_u8_slab[o0 * OPT_U8_STRIDE..o1 * OPT_U8_STRIDE];
                let oown_row = &mut ob.opt_owner[o0..o1];
                ofp16_row.fill(0);
                oi16_row.fill(0);
                ou8_row.fill(0);
                oown_row.fill(0);
                encode_one_v21_slabs(
                    bi, st, hist, opts, None, pack_len, privileged, data, fp16_row, u8_row,
                    i16_row, ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
                );
            } else {
                encode_one_v21_slabs(
                    bi, st, hist, opts, None, pack_len, privileged, data, fp16_row, u8_row,
                    i16_row, &mut [], &mut [], &mut [], &mut [], ps_opt, pfp_opt,
                );
            }
        }
    } else {
        let p_fp16 = SendMutPtr(state_bufs.fp16_slab.as_mut_ptr());
        let p_u8 = SendMutPtr(state_bufs.int_u8_slab.as_mut_ptr());
        let p_i16 = SendMutPtr(state_bufs.int_i16_slab.as_mut_ptr());
        let (p_ofp16, p_oi16, p_ou8, p_oown, p_ocnt) = if let Some(ref mut ob) = opt_bufs {
            (
                SendMutPtr(ob.opt_fp16.as_mut_ptr()),
                SendMutPtr(ob.opt_i16_slab.as_mut_ptr()),
                SendMutPtr(ob.opt_u8_slab.as_mut_ptr()),
                SendMutPtr(ob.opt_owner.as_mut_ptr()),
                SendMutPtr(ob.opt_counts.as_mut_ptr()),
            )
        } else {
            (
                SendMutPtr(std::ptr::null_mut()),
                SendMutPtr(std::ptr::null_mut()),
                SendMutPtr(std::ptr::null_mut()),
                SendMutPtr(std::ptr::null_mut()),
                SendMutPtr(std::ptr::null_mut()),
            )
        };
        let (p_ps, p_pfp) = if privileged {
            (
                SendMutPtr(
                    state_bufs
                        .priv_sets
                        .as_deref_mut()
                        .expect("validated")
                        .as_mut_ptr(),
                ),
                SendMutPtr(
                    state_bufs
                        .priv_fp16_slab
                        .as_deref_mut()
                        .expect("validated")
                        .as_mut_ptr(),
                ),
            )
        } else {
            (
                SendMutPtr(std::ptr::null_mut()),
                SendMutPtr(std::ptr::null_mut()),
            )
        };

        (0..b).into_par_iter().for_each(|bi| {
            let (st, hist, raw_opts) = items[bi];
            let opts = if include_opts { raw_opts } else { &empty_opts[..] };
            let o0 = offsets[bi];
            let o1 = offsets[bi + 1];
            let m = o1 - o0;
            unsafe {
                let fp16_row =
                    std::slice::from_raw_parts_mut(p_fp16.ptr().add(bi * fp16_stride), fp16_stride);
                let u8_row =
                    std::slice::from_raw_parts_mut(p_u8.ptr().add(bi * u8_stride), u8_stride);
                let i16_row =
                    std::slice::from_raw_parts_mut(p_i16.ptr().add(bi * i16_stride), i16_stride);
                fp16_row.fill(0);
                u8_row.fill(0);
                i16_row.fill(0);
                let (ps_opt, pfp_opt) = if privileged {
                    let ps = std::slice::from_raw_parts_mut(
                        p_ps.ptr().add(bi * V::PRIV_SLOTS),
                        V::PRIV_SLOTS,
                    );
                    let pfp = std::slice::from_raw_parts_mut(
                        p_pfp.ptr().add(bi * PRIV_FP16_STRIDE),
                        PRIV_FP16_STRIDE,
                    );
                    ps.fill(0);
                    pfp.fill(0);
                    (Some(ps), Some(pfp))
                } else {
                    (None, None)
                };
                if include_opts {
                    *p_ocnt.ptr().add(bi) = m as i32;
                    let ofp16_row = if m > 0 {
                        let s = std::slice::from_raw_parts_mut(
                            p_ofp16.ptr().add(o0 * OPT_NUMBERS_V21),
                            m * OPT_NUMBERS_V21,
                        );
                        s.fill(0);
                        s
                    } else {
                        &mut []
                    };
                    let oi16_row = if m > 0 {
                        let s = std::slice::from_raw_parts_mut(
                            p_oi16.ptr().add(o0 * OPT_I16_STRIDE),
                            m * OPT_I16_STRIDE,
                        );
                        s.fill(0);
                        s
                    } else {
                        &mut []
                    };
                    let ou8_row = if m > 0 {
                        let s = std::slice::from_raw_parts_mut(
                            p_ou8.ptr().add(o0 * OPT_U8_STRIDE),
                            m * OPT_U8_STRIDE,
                        );
                        s.fill(0);
                        s
                    } else {
                        &mut []
                    };
                    let oown_row = if m > 0 {
                        let s = std::slice::from_raw_parts_mut(p_oown.ptr().add(o0), m);
                        s.fill(0);
                        s
                    } else {
                        &mut []
                    };
                    encode_one_v21_slabs(
                        bi, st, hist, opts, None, pack_len, privileged, data, fp16_row, u8_row,
                        i16_row, ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
                    );
                } else {
                    encode_one_v21_slabs(
                        bi, st, hist, opts, None, pack_len, privileged, data, fp16_row, u8_row,
                        i16_row, &mut [], &mut [], &mut [], &mut [], ps_opt, pfp_opt,
                    );
                }
            }
        });
    }

    Ok(EncodedV21IntoMeta {
        batch_size: b,
        pack_len,
        total_options,
        privileged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::engine;
    use arknova_core::ids::{MapId, Ruleset, PROMO_ALL};
    use arknova_core::rng::GameRng;
    use arknova_core::state::GameConfig;

    #[test]
    fn v21u_header_and_stride_contract() {
        assert_eq!(SCALARS_V18_DIM, 815);
        assert_eq!(SCALARS_V21_DIM, 962);
        assert_eq!(ACTION_SLOTS_V21_DIM, 160);
        assert_eq!(PUB_HISTORY_V2_DIM, 130);
        assert_eq!(U4P_EXTRA_DIM, 200);
        assert_eq!(FP16_STATE_HEADER, 1452);
        assert_eq!(SET_EXTRA_V21, 24);
        assert_eq!(MAP_DYN_V21, 23);
        assert_eq!(INT_MAP_DYN_BYTES, 5336);
        assert_eq!(int_i16_stride(64), 70);
        assert_eq!(int_u8_stride(64), 5400);
        assert_eq!(fp16_state_stride(64), 1452 + 64 * 24);
        assert_eq!(OPT_NUMBERS_V21, 42);
    }

    #[test]
    fn v21u_zero_leak_and_u4p_priv_contract_across_2p_3p_4p_base_and_marine() {
        let gd = game_data();
        let maps = [MapId::Map0, MapId::PlanA, MapId::Plan5a, MapId::Plan11];
        for &(n_p, use_marine, use_draft, peaceful) in &[
            (2u8, true, true, false),
            (2u8, false, false, false),
            (2u8, true, false, true),
            (3u8, true, true, false),
            (3u8, false, false, false),
            (4u8, true, true, false),
            (4u8, false, false, false),
        ] {
            let rs = if use_marine {
                Ruleset::Marine
            } else {
                Ruleset::Base
            };
            let gcfg = GameConfig::with_seat_maps_slice(
                n_p,
                rs,
                use_draft,
                peaceful,
                PROMO_ALL,
                &maps[..n_p as usize],
            );
            let seed = 20390001 + (n_p as u64) * 100 + u64::from(use_marine) * 10 + u64::from(peaceful);
            let mut st = engine::new_game_with_config(seed, &gcfg, gd, false);
            let mut hist = PublicHistoryTracker::new();
            let mut rng = GameRng::fast(seed ^ 0x5A5A);

            for step in 0..80 {
                if st.over {
                    break;
                }
                let actor = engine::to_move(&st);
                let opts = engine::legal_options(&st, gd);
                if step == 1 || step == 25 || step == 60 {
                    let b1 = encode_batch_v21_slabs(
                        &[(&st, Some(&hist), opts.as_slice())],
                        false,
                        Some(80),
                        gd,
                    );
                    // Verify u4p_extra zeroing on 2P and second block zeroing on 3P
                    let u4p_sl = &b1.fp16_slab[1252..1452];
                    if n_p == 2 {
                        assert!(
                            u4p_sl.iter().all(|&x| x == 0),
                            "2P u4p_extra must be strictly all-zero!"
                        );
                    } else if n_p == 3 {
                        assert!(
                            u4p_sl[100..200].iter().all(|&x| x == 0),
                            "3P u4p_extra[100..200] must be strictly all-zero!"
                        );
                    }
                    // Verify maps_dyn inactive seats are strictly all-zero
                    let seat_bytes = V::N_CELLS * MAP_DYN_V21;
                    for r in (n_p as usize)..V21U_MAX_SEATS {
                        assert!(
                            b1.int_u8_slab[r * seat_bytes..(r + 1) * seat_bytes]
                                .iter()
                                .all(|&x| x == 0),
                            "inactive maps_dyn seat {r} must be all-zero for n_p={n_p}"
                        );
                    }
                    // Perturb ALL opponent hidden zones and verify 0-bit invariance!
                    let mut st_p = st.clone();
                    rng.shuffle(&mut st_p.deck);
                    rng.shuffle(&mut st_p.final_deck);
                    rng.shuffle(&mut st_p.final_discard);
                    for s in 0..(n_p as usize) {
                        if s == actor as usize {
                            continue;
                        }
                        if !st_p.players[s].hand.is_empty()
                            && st_p.deck.len() >= st_p.players[s].hand.len()
                        {
                            for hc in &mut st_p.players[s].hand {
                                if let Some(dc) = st_p.deck.pop() {
                                    let old = *hc;
                                    *hc = dc;
                                    st_p.deck.insert(0, old);
                                }
                            }
                        }
                        if !st_p.players[s].final_cards.is_empty() && !st_p.final_deck.is_empty() {
                            std::mem::swap(
                                &mut st_p.players[s].final_cards[0],
                                &mut st_p.final_deck[0],
                            );
                        }
                    }
                    st_p.rng = GameRng::fast(999_999 + step as u64);
                    let opts_p = engine::legal_options(&st_p, gd);
                    assert_eq!(opts, opts_p);
                    let b2 = encode_batch_v21_slabs(
                        &[(&st_p, Some(&hist), opts_p.as_slice())],
                        false,
                        Some(80),
                        gd,
                    );
                    assert_eq!(b1.fp16_slab, b2.fp16_slab, "fp16_slab leaked n_p={n_p} step={step}");
                    assert_eq!(b1.int_u8_slab, b2.int_u8_slab, "int_u8_slab leaked");
                    assert_eq!(b1.int_i16_slab, b2.int_i16_slab, "int_i16_slab leaked");
                    assert_eq!(b1.opt_fp16, b2.opt_fp16, "opt_fp16 leaked");
                    assert_eq!(b1.opt_i16_slab, b2.opt_i16_slab, "opt_i16_slab leaked");
                    assert_eq!(b1.opt_u8_slab, b2.opt_u8_slab, "opt_u8_slab leaked");

                    // RT-84: privileged=true on mixed/3P/4P must NOT error, and MUST zero priv_slab on 3P/4P!
                    let bp = encode_batch_v21_slabs(
                        &[(&st, Some(&hist), opts.as_slice())],
                        true,
                        Some(80),
                        gd,
                    );
                    assert_eq!(bp.priv_sets.len(), V::PRIV_SLOTS);
                    assert_eq!(bp.priv_fp16_slab.len(), PRIV_FP16_STRIDE);
                    if n_p >= 3 {
                        assert!(
                            bp.priv_sets.iter().all(|&x| x == 0),
                            "3P/4P priv_sets must be deterministically zeroed (RT-84)!"
                        );
                        assert!(
                            bp.priv_fp16_slab.iter().all(|&x| x == 0),
                            "3P/4P priv_fp16_slab must be deterministically zeroed (RT-84)!"
                        );
                    }
                }
                let idx = rng.randrange(opts.len());
                let pre = st.clone();
                engine::step_trusted(&mut st, &opts[idx], gd);
                hist.record_public_action(actor, &pre, &opts[idx], &st, gd);
            }
        }
    }

    #[test]
    fn v21u_mixed_2p_3p_4p_batch_into_and_as_seats_parity() {
        let gd = game_data();
        let maps = [MapId::Map0, MapId::PlanA, MapId::Plan5a, MapId::Plan11];
        let mut states = Vec::new();
        let mut hists = Vec::new();
        let mut opt_vecs = Vec::new();
        for g in 0..18usize {
            let n_p = [2u8, 3u8, 4u8][g % 3];
            let rs = if g % 2 == 0 {
                Ruleset::Marine
            } else {
                Ruleset::Base
            };
            let gcfg = GameConfig::with_seat_maps_slice(
                n_p,
                rs,
                rs == Ruleset::Marine,
                false,
                PROMO_ALL,
                &maps[..n_p as usize],
            );
            let mut st = engine::new_game_with_config(20390500 + g as u64, &gcfg, gd, false);
            let mut hist = PublicHistoryTracker::new();
            let mut rng = GameRng::fast(20390600 + g as u64);
            for _ in 0..25 {
                if st.over {
                    break;
                }
                let actor = engine::to_move(&st);
                let opts = engine::legal_options(&st, gd);
                let idx = rng.randrange(opts.len());
                let pre = st.clone();
                engine::step_trusted(&mut st, &opts[idx], gd);
                hist.record_public_action(actor, &pre, &opts[idx], &st, gd);
            }
            if !st.over {
                let opts = engine::legal_options(&st, gd);
                states.push(st);
                hists.push(hist);
                opt_vecs.push(opts);
            }
        }
        let items: Vec<_> = states
            .iter()
            .zip(hists.iter())
            .zip(opt_vecs.iter())
            .map(|((s, h), o)| (s, Some(h), o.as_slice()))
            .collect();
        let ref_b = encode_batch_v21_slabs(&items, true, None, gd);
        let b = ref_b.batch_size;
        let pk = ref_b.pack_len;
        let m = ref_b.total_options;
        let mut fp16_buf = vec![0xBEEFu16; b * fp16_state_stride(pk) + 64];
        let mut u8_buf = vec![0xA5u8; b * int_u8_stride(pk) + 64];
        let mut i16_buf = vec![-777i16; b * int_i16_stride(pk) + 64];
        let mut ps_buf = vec![-999i16; b * V::PRIV_SLOTS + 16];
        let mut pfp_buf = vec![0xCAFEu16; b * PRIV_FP16_STRIDE + 16];
        let mut ofp16_buf = vec![0xDEADu16; m * OPT_NUMBERS_V21 + 64];
        let mut oi16_buf = vec![-555i16; m * OPT_I16_STRIDE + 64];
        let mut ou8_buf = vec![0x5Au8; m * OPT_U8_STRIDE + 64];
        let mut ocnt_buf = vec![-1i32; b + 8];
        let mut oown_buf = vec![-1i32; m + 16];

        let mut sb = PackedV21StateBuffers {
            fp16_slab: &mut fp16_buf,
            int_u8_slab: &mut u8_buf,
            int_i16_slab: &mut i16_buf,
            priv_sets: Some(&mut ps_buf),
            priv_fp16_slab: Some(&mut pfp_buf),
        };
        let mut ob = PackedV21OptionBuffers {
            opt_fp16: &mut ofp16_buf,
            opt_i16_slab: &mut oi16_buf,
            opt_u8_slab: &mut ou8_buf,
            opt_counts: &mut ocnt_buf,
            opt_owner: &mut oown_buf,
        };
        let meta = encode_batch_v21_slabs_into(&items, true, None, gd, &mut sb, Some(&mut ob))
            .expect("mixed 2P/3P/4P into encode must succeed");
        assert_eq!(meta.batch_size, b);
        assert_eq!(&fp16_buf[..ref_b.fp16_slab.len()], &ref_b.fp16_slab[..]);
        assert_eq!(&u8_buf[..ref_b.int_u8_slab.len()], &ref_b.int_u8_slab[..]);
        assert_eq!(&i16_buf[..ref_b.int_i16_slab.len()], &ref_b.int_i16_slab[..]);
        assert_eq!(&ps_buf[..ref_b.priv_sets.len()], &ref_b.priv_sets[..]);
        assert_eq!(&pfp_buf[..ref_b.priv_fp16_slab.len()], &ref_b.priv_fp16_slab[..]);

        // Verify multiseat as_seats bootstrap encoding across all seats of all states!
        let mut seat_items = Vec::new();
        for (st, hist) in states.iter().zip(hists.iter()) {
            for s in 0..st.n_players() {
                seat_items.push((st, Some(hist), s));
            }
        }
        let sb_ms = encode_batch_v21_slabs_as_seats(&seat_items, true, None, gd);
        assert_eq!(sb_ms.batch_size, seat_items.len());
        assert_eq!(sb_ms.total_options, 0);
        for (bi, &(st, _, _)) in seat_items.iter().enumerate() {
            if st.n_players() >= 3 {
                assert!(sb_ms.priv_sets[bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS]
                    .iter()
                    .all(|&x| x == 0));
                assert!(
                    sb_ms.priv_fp16_slab[bi * PRIV_FP16_STRIDE..(bi + 1) * PRIV_FP16_STRIDE]
                        .iter()
                        .all(|&x| x == 0)
                );
            }
        }
    }
}
