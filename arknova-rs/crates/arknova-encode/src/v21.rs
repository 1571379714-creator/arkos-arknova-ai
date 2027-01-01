//! Arkos 2.2 native `enc_v21` feature encoder & 3-slab `fp16` packing (100% isolated from `v17.rs`).
//!
//! Design & Safety Guarantees:
//! - ZERO edits to `v17.rs` -> frozen `4.5B` & `2.0-5.5B` stay `max|d_logit| == 0.0` bit-identical.
//! - Reuses `v17::encode_one_packed_into_v20` for exact `v18`/`v20` prefixes, layering native `v21`
//!   public features via a single-pass per-state `PlayerSpatialCache` (`O(1)` bitmask ops per
//!   build/action option -> `< 1.15x` encode overhead per HR-5).
//! - 100% Zero Private-Info Leakage: public slabs NEVER read `opp.hand`, `opp.final_cards`,
//!   `opp.stored_cards` contents, `deck`, `final_deck`, `final_discard`, `rng`, `opp.tucked`
//!   contents, `opp.marine_pouches` contents, or opponent `action_draft` packets/pool.
//! - Segregated `priv_slab` (`priv_sets`, `priv_fp16_slab`) is only populated when
//!   `privileged == true` and kept physically separate from the 3 public slabs (`fp16_slab`,
//!   `int_slab`, `opt_slab`).

use crate::public_history::{encode_pub_history_v2, PUB_HISTORY_V2_DIM};
use crate::v17::{
    self, count_present_set_slots, EncodeConfig, PackedOneOptions, PACKED_SLOT_KIND_PAD,
};
use crate::vocab as V;
use arknova_core::actions::animals;
use arknova_core::data::{AccommodationKind, GameData, Map0Def};
use arknova_core::ids::{
    ActionKind, BuildingKind, CardId, CardType, CellId, ProjectCategory, ResourceKind, Terrain,
    TokenKind, N_PLAYERS,
};
use arknova_core::public_history::PublicHistoryTracker;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, Frame, GameState, Player, ProjectSlotOwner};
use arknova_core::tables as T;
use rayon::prelude::*;

pub const V21_VERSION: u32 = 21;

/// Native `v21` public scalar vector: `493` (v17/v18) + `70` (v20_global) + `77` (v21 native) = `640`.
pub const SCALARS_V21_DIM: usize = V::TOTAL_SCALARS_2P + V::V20_GLOBAL_DIM + 77;
/// Explicit action-slot token tensor: `2` seats x `5` actions x `16` features = `160`.
pub const ACTION_SLOTS_SEATS: usize = 2;
pub const ACTION_SLOTS_COUNT: usize = 5;
pub const ACTION_SLOT_FEAT_DIM: usize = 16;
pub const ACTION_SLOTS_V21_DIM: usize = ACTION_SLOTS_SEATS * ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM;
/// Per-card packed extras: `18` (v20) + `6` (v21 housing/cost/display/project deficit) = `24`.
pub const SET_EXTRA_V21: usize = V::SET_EXTRA_V20 + 6;
/// Per-cell dynamic map features (`u8`): `21` (v20) + `2` (v21 frontier + incomplete region/AI) = `23`.
pub const MAP_DYN_V21: usize = V::MAP_DYN_V20 + 2;
/// Per-option numerical features (`fp16`): `34` (v20) + `8` (v21 slot-tempo / build-synergy) = `42`.
pub const OPT_NUMBERS_V21: usize = V::OPT_NUMBERS_V20 + 8;

/// Fixed `fp16` header elements per state before `packed_set_extras`:
/// `scalars_v21[640] + action_slots[160] + pub_history_v2[130] = 930`.
pub const FP16_STATE_HEADER: usize = SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM + PUB_HISTORY_V2_DIM;

/// Fixed byte size of `maps_dyn` per state: `2 * 58 * 23 = 2668` bytes.
pub const INT_MAP_DYN_BYTES: usize = 2 * V::N_CELLS * MAP_DYN_V21;
/// Coalesced `int_u8_slab` stride per state: `maps_dyn[2668] + packed_slot_kind[pack_len]`.
#[inline]
pub const fn int_u8_stride(pack_len: usize) -> usize {
    INT_MAP_DYN_BYTES + pack_len
}
/// Coalesced `int_i16_slab` stride per state: `context[2] + maps_bid[2] + packed_card_ids[pack_len]`.
#[inline]
pub const fn int_i16_stride(pack_len: usize) -> usize {
    4 + pack_len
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

fn write_action_slots_v21(state: &GameState, me_idx: usize, data: &GameData, out: &mut [f32]) {
    debug_assert_eq!(out.len(), ACTION_SLOTS_V21_DIM);
    out.fill(0.0);
    let opp_idx = 1 - me_idx;
    let borrowed_act = state.borrowed.map(|(a, _, _)| a);
    for (si, &seat) in [me_idx, opp_idx].iter().enumerate() {
        let pl = &state.players[seat];
        let has_slots = !pl.slots.is_empty();
        for a in ActionKind::ALL {
            let base = (si * 5 + a.idx()) * ACTION_SLOT_FEAT_DIM;
            if has_slots {
                if let Some(slot_i) = raw_slot_idx(pl, a) {
                    if slot_i < 5 {
                        out[base + slot_i] = 1.0;
                    }
                }
                out[base + 5] = div_f32(pl.action_power(a, data), 5);
            }
            out[base + 6] = f32::from(pl.is_upgraded(a));
            let var = (pl.action_variants[a.idx()] as usize).min(4);
            out[base + 7 + var] = 1.0;
            let (mut v, mut c, mut m) = (0i32, 0i32, 0i32);
            for &tk in &pl.action_tokens[a.idx()] {
                match tk {
                    TokenKind::Venom => v += 1,
                    TokenKind::Constriction => c += 1,
                    TokenKind::Multiplier => m += 1,
                }
            }
            out[base + 12] = div_f32(v, 2);
            out[base + 13] = div_f32(c, 2);
            out[base + 14] = div_f32(m, 2);
            out[base + 15] = f32::from(si == 0 && borrowed_act == Some(a));
        }
    }
}

fn write_v21_scalar_extras(
    state: &GameState,
    frame: &Frame,
    me_idx: usize,
    me_cache: &PlayerSpatialCache,
    opp_cache: &PlayerSpatialCache,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), 77);
    out.fill(0.0);
    let opp_idx = 1 - me_idx;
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
    out[11] = ((T::BREAK_TRACK_2P - state.break_pos).max(0) as f32) / (T::BREAK_TRACK_2P as f32);
    out[12] = (me_cache.est_break_income as f32) / 40.0;
    out[13] = (opp_cache.est_break_income as f32) / 40.0;
    out[14] = (me.hand.len().saturating_sub(me.hand_limit()) as f32) / 5.0;
    out[15] = (opp.hand.len().saturating_sub(opp.hand_limit()) as f32) / 5.0;
    out[16] = (max_break_push_power(me, data) as f32) / 5.0;
    out[17] = (max_break_push_power(opp, data) as f32) / 5.0;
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
    out[76] = f32::from(can_support_any_project_public(state, opp_idx, data));
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_v21_card_extras(
    state: &GameState,
    me_idx: usize,
    me_cache: &PlayerSpatialCache,
    opp_rep_folders: usize,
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
    let me = &state.players[me_idx];
    let opp_idx = 1 - me_idx;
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
                    out6[3] = f32::from(fidx < opp_rep_folders);
                }
            }
        }
        4 => {
            if let Some(ref proj) = card.project {
                let me_m = scoring::metric(state, me_idx, &proj.metric, data);
                let opp_m = scoring::metric(state, opp_idx, &proj.metric, data);
                for ps in &proj.slots {
                    let ti = (ps.position as usize).saturating_sub(1);
                    if ti < 3 && ps.min_required > 0 {
                        out6[ti] = ((me_m - ps.min_required) as f32 / 5.0).clamp(-1.0, 1.0);
                        out6[3 + ti] = ((opp_m - ps.min_required) as f32 / 5.0).clamp(-1.0, 1.0);
                    }
                }
                if card.project_category == Some(ProjectCategory::Release) {
                    if let Some(tag) = card.project_icon {
                        let me_has = me.zoo_cards.iter().any(|&c| {
                            let cd = data.card(c);
                            cd.card_type == CardType::Animal
                                && !me.is_rescued(c)
                                && cd.tags.contains(&tag)
                        });
                        let opp_pl = &state.players[opp_idx];
                        let opp_has = opp_pl.zoo_cards.iter().any(|&c| {
                            let cd = data.card(c);
                            cd.card_type == CardType::Animal
                                && !opp_pl.is_rescued(c)
                                && cd.tags.contains(&tag)
                        });
                        out6[0] = f32::from(me_has);
                        out6[3] = f32::from(opp_has);
                    }
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn write_map_dyn_v21_seat(
    player: &Player,
    cache: &PlayerSpatialCache,
    v20_seat: &[u8],
    map_def: &Map0Def,
    dst_seat: &mut [u8],
) {
    debug_assert_eq!(v20_seat.len(), V::N_CELLS * V::MAP_DYN_V20);
    debug_assert_eq!(dst_seat.len(), V::N_CELLS * MAP_DYN_V21);

    let bits = &map_def.bits;
    let free_plain = bits.plain_mask & !player.zoo.occ_mask;
    let frontier_mask = if player.zoo.occ_mask == 0 {
        free_plain & bits.border_mask
    } else {
        free_plain & player.zoo.occ_adj_mask
    };
    let inc_mask = cache.incomplete_region_mask;

    for ci in 0..V::N_CELLS {
        let s0 = ci * V::MAP_DYN_V20;
        let d0 = ci * MAP_DYN_V21;
        dst_seat[d0..d0 + V::MAP_DYN_V20].copy_from_slice(&v20_seat[s0..s0 + V::MAP_DYN_V20]);
        let bit = 1u64 << ci;
        dst_seat[d0 + V::MAP_DYN_V20] = u8::from((frontier_mask & bit) != 0);
        dst_seat[d0 + V::MAP_DYN_V20 + 1] = u8::from((inc_mask & bit) != 0);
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
    v20_opt_nums: &[f32],
    data: &GameData,
    out8: &mut [f32; 8],
) {
    out8.fill(0.0);
    let me = &state.players[me_idx];
    let map_def = data.map(me.zoo.map_id);
    let bits = &map_def.bits;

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
            out8[3] =
                f32::from(break_push > 0 && state.break_pos + break_push >= T::BREAK_TRACK_2P);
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
                v20_opt_nums[V::OPTION_NUMBERS] * 20.0,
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
                BuildingKind::SmallAquarium | BuildingKind::LargeAquarium | BuildingKind::Tunnel => {
                    need.accepts_aquarium
                }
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

/// Complete coalesced 3-slab (+ segregated `priv_slab`) encoded batch for Arkos 2.2.
#[derive(Clone, Debug)]
pub struct EncodedBatchV21Slabs {
    pub batch_size: usize,
    pub pack_len: usize,
    pub total_options: usize,
    pub privileged: bool,

    // Slab 1 (Public fp16): [B, 930 + 24 * pack_len] u16 (IEEE-754 f16 bits)
    pub fp16_slab: Vec<u16>,

    // Slab 2 (Public int):
    // - int_u8_slab:  [B, 2668 + pack_len] u8  = [maps_dyn(2*58*23) | packed_slot_kind(pack_len)]
    // - int_i16_slab: [B, 4 + pack_len]    i16 = [context(2) | maps_bid(2) | packed_card_ids(pack_len)]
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

    // Segregated Slab 4 (Privileged critic ONLY — empty when `!privileged`!)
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
    let frame = state
        .stack
        .last()
        .expect("empty stack in encode_one_v21_slabs");
    let me_idx = frame.player() as usize;
    let opp_idx = 1 - me_idx;
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];

    let cfg = EncodeConfig {
        max_seats: N_PLAYERS,
        privileged,
        compact_option_cells: true,
        omit_option_effects: true,
        v18_housing: true,
    };

    let (maps_dyn_row, slot_kind_row) = int_u8_row.split_at_mut(INT_MAP_DYN_BYTES);
    let (ctx_bid, card_ids_row) = int_i16_row.split_at_mut(4);
    let (ctx_row, bid_row) = ctx_bid.split_at_mut(2);

    let mut scalars_v18 = [0.0f32; V::TOTAL_SCALARS_2P];
    let mut v20_glob = [0.0f32; V::V20_GLOBAL_DIM];
    let mut maps_dyn_v20 = [0u8; 2 * V::N_CELLS * V::MAP_DYN_V20];
    let mut set_extras_v20 = vec![0.0f32; pack_len * V::SET_EXTRA_V20];

    let m = options.len();
    let mut opt_nums_v20 = vec![0.0f32; m * V::OPT_NUMBERS_V20];
    let mut opt_words_tmp = vec![0i16; m * 3];
    let mut opt_cards_tmp = vec![0i16; m * 5];
    let mut opt_cells_tmp = vec![V::N_CELLS as u8; m * V::MAX_OPTION_CELLS];
    let mut opt_pslots_tmp = vec![0i16; m * 5];
    let mut opt_bcat_tmp = vec![12u8; m];

    let mut priv_pos_f32 = [0.0f32; V::PRIV_SLOTS];
    let mut priv_sc_f32 = [0.0f32; V::PRIV_SCALARS];
    let mut priv_sets_dummy = [0i16; V::PRIV_SLOTS];

    let priv_out = if privileged {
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
        None
    };

    let opt_out = if m > 0 {
        Some(PackedOneOptions {
            batch_idx: bi,
            options,
            words: &mut opt_words_tmp,
            cards: &mut opt_cards_tmp,
            numbers: &mut opt_nums_v20,
            cell_ids: &mut opt_cells_tmp,
            packed_slots: &mut opt_pslots_tmp,
            build_cat: &mut opt_bcat_tmp,
            owner: opt_owner_rows,
        })
    } else {
        None
    };

    v17::encode_one_packed_into_v20(
        state,
        pack_len,
        cfg,
        true,
        data,
        &mut scalars_v18,
        ctx_row,
        card_ids_row,
        &mut set_extras_v20,
        slot_kind_row,
        &mut maps_dyn_v20,
        bid_row,
        priv_out,
        opt_out,
        Some(&mut v20_glob),
    );

    let me_cache = PlayerSpatialCache::build(me, data);
    let opp_cache = PlayerSpatialCache::build(opp, data);

    // 1. scalars_v21[640] -> fp16_row[0..640]
    let mut v21_sc_ext = [0.0f32; 77];
    write_v21_scalar_extras(state, frame, me_idx, &me_cache, &opp_cache, data, &mut v21_sc_ext);
    for (i, &x) in scalars_v18.iter().enumerate() {
        fp16_row[i] = f32_to_f16_bits(x);
    }
    let off_v20 = V::TOTAL_SCALARS_2P;
    for (i, &x) in v20_glob.iter().enumerate() {
        fp16_row[off_v20 + i] = f32_to_f16_bits(x);
    }
    let off_v21 = off_v20 + V::V20_GLOBAL_DIM;
    for (i, &x) in v21_sc_ext.iter().enumerate() {
        fp16_row[off_v21 + i] = f32_to_f16_bits(x);
    }

    // 2. action_slots[160] -> fp16_row[640..800]
    let mut act_slots = [0.0f32; ACTION_SLOTS_V21_DIM];
    write_action_slots_v21(state, me_idx, data, &mut act_slots);
    let off_as = SCALARS_V21_DIM;
    for (i, &x) in act_slots.iter().enumerate() {
        fp16_row[off_as + i] = f32_to_f16_bits(x);
    }

    // 3. pub_history_v2[130] -> fp16_row[800..930]
    let mut ph2 = [0.0f32; PUB_HISTORY_V2_DIM];
    if let Some(hist) = history {
        encode_pub_history_v2(hist, me_idx as u8, state, &mut ph2);
    }
    let off_ph = SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM;
    for (i, &x) in ph2.iter().enumerate() {
        fp16_row[off_ph + i] = f32_to_f16_bits(x);
    }

    // 4. packed_set_extras_v21[pack_len * 24] -> fp16_row[930..]
    let display_hidden = matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. });
    let opp_rep_folders = T::reputation_folders(opp.reputation);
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
        let src_row = &set_extras_v20[p * V::SET_EXTRA_V20..(p + 1) * V::SET_EXTRA_V20];
        let dst_row = &mut fp16_row[off_se + p * SET_EXTRA_V21..off_se + (p + 1) * SET_EXTRA_V21];
        if sk == PACKED_SLOT_KIND_PAD || card_ids_row[p] <= 0 {
            dst_row.fill(0);
            continue;
        }
        for k in 0..V::SET_EXTRA_V20 {
            dst_row[k] = f32_to_f16_bits(src_row[k]);
        }
        let cid = CardId(card_ids_row[p] as u16);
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
            &me_cache,
            opp_rep_folders,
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

    // 5. maps_dyn_v21[2, 58, 23] u8
    let s20 = V::N_CELLS * V::MAP_DYN_V20;
    let s21 = V::N_CELLS * MAP_DYN_V21;
    write_map_dyn_v21_seat(
        me,
        &me_cache,
        &maps_dyn_v20[0..s20],
        data.map(me.zoo.map_id),
        &mut maps_dyn_row[0..s21],
    );
    write_map_dyn_v21_seat(
        opp,
        &opp_cache,
        &maps_dyn_v20[s20..2 * s20],
        data.map(opp.zoo.map_id),
        &mut maps_dyn_row[s21..2 * s21],
    );

    // 6. Options: coalesce opt_fp16[M, 42], opt_i16_slab[M, 13], opt_u8_slab[M, 6]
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
            collect_unhoused_hand_animals(me, &me_cache, data, &mut unhoused_buf)
        } else {
            0
        };
        let unhoused_sl = &unhoused_buf[..n_unhoused];
        for (oi, opt) in options.iter().enumerate() {
            let src_n = &opt_nums_v20[oi * V::OPT_NUMBERS_V20..(oi + 1) * V::OPT_NUMBERS_V20];
            let dst_n = &mut opt_fp16_rows[oi * OPT_NUMBERS_V21..(oi + 1) * OPT_NUMBERS_V21];
            for k in 0..V::OPT_NUMBERS_V20 {
                dst_n[k] = f32_to_f16_bits(src_n[k]);
            }
            let mut ext8 = [0.0f32; 8];
            write_option_v21_extras(
                state,
                frame,
                me_idx,
                &me_cache,
                unhoused_sl,
                opt,
                src_n,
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

    // 7. Segregated priv_fp16_slab[59] (strictly skipped when !privileged!)
    if privileged {
        if let Some(pfp) = priv_fp16_row {
            for (i, &x) in priv_pos_f32.iter().enumerate() {
                pfp[i] = f32_to_f16_bits(x);
            }
            for (i, &x) in priv_sc_f32.iter().enumerate() {
                pfp[V::PRIV_SLOTS + i] = f32_to_f16_bits(x);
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
    let b = items.len();
    let mut max_present = 1usize;
    let mut offsets = Vec::with_capacity(b + 1);
    let mut opt_counts = Vec::with_capacity(b);
    let mut total_options = 0usize;
    offsets.push(0usize);
    for &(st, _, opts) in items {
        let p = count_present_set_slots(st);
        if p > max_present {
            max_present = p;
        }
        let m = opts.len();
        opt_counts.push(m as i32);
        total_options += m;
        offsets.push(total_options);
    }
    let pack_len = pack_len_override
        .map(|pl| pl.max(max_present))
        .unwrap_or_else(|| {
            let a = max_present.div_ceil(16) * 16;
            a.clamp(16, V::N_SET_SLOTS_2P)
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
                    bi, st, hist, opts, pack_len, privileged, data, fp16_row, u8_row, i16_row,
                    ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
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

/// Caller-owned flat mutable slices for zero-allocation `enc_v21` state encoding.
pub struct PackedV21StateBuffers<'a> {
    pub fp16_slab: &'a mut [u16],
    pub int_u8_slab: &'a mut [u8],
    pub int_i16_slab: &'a mut [i16],
    pub priv_sets: Option<&'a mut [i16]>,
    pub priv_fp16_slab: Option<&'a mut [u16]>,
}

/// Caller-owned flat mutable slices for zero-allocation `enc_v21` option encoding.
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

/// Zero-allocation batch `v21` 3-slab encoder writing tightly packed `(B, pack_len)` rows directly
/// into caller-owned flat pinned staging buffers.
///
/// Strictly idempotent on `Err(...)`: validates ALL slice capacities BEFORE modifying any output byte.
/// When `!privileged`, `priv_sets` / `priv_fp16_slab` are NEVER read or written (zero-leak CB-3).
/// When `opt_bufs` is `None`, option slices are NEVER touched.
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
            a.clamp(16, V::N_SET_SLOTS_2P)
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

    // 2. Write tightly packed rows with per-row zero-init (bit-identical to fresh vec![0; ...]).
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
                    bi, st, hist, opts, pack_len, privileged, data, fp16_row, u8_row, i16_row,
                    ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
                );
            } else {
                encode_one_v21_slabs(
                    bi, st, hist, opts, pack_len, privileged, data, fp16_row, u8_row, i16_row,
                    &mut [], &mut [], &mut [], &mut [], ps_opt, pfp_opt,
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
                SendMutPtr(state_bufs.priv_sets.as_deref_mut().expect("validated").as_mut_ptr()),
                SendMutPtr(
                    state_bufs
                        .priv_fp16_slab
                        .as_deref_mut()
                        .expect("validated")
                        .as_mut_ptr(),
                ),
            )
        } else {
            (SendMutPtr(std::ptr::null_mut()), SendMutPtr(std::ptr::null_mut()))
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
                        bi, st, hist, opts, pack_len, privileged, data, fp16_row, u8_row, i16_row,
                        ofp16_row, oi16_row, ou8_row, oown_row, ps_opt, pfp_opt,
                    );
                } else {
                    encode_one_v21_slabs(
                        bi, st, hist, opts, pack_len, privileged, data, fp16_row, u8_row, i16_row,
                        &mut [], &mut [], &mut [], &mut [], ps_opt, pfp_opt,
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
    use arknova_core::ids::MapId;
    use arknova_core::rng::GameRng;

    #[test]
    fn f32_f16_roundtrip_accuracy() {
        for &x in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0 / 3.0,
            -0.75,
            12.5,
            65000.0,
            -65000.0,
        ] {
            let bits = f32_to_f16_bits(x);
            let y = f16_bits_to_f32(bits);
            assert!((x - y).abs() <= x.abs() * 1e-3 + 1e-4, "x={x} y={y}");
        }
        assert_eq!(f32_to_f16_bits(f32::NAN), 0);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFBFF);
    }

    #[test]
    fn v21_zero_private_info_leak_all_hidden_zones() {
        let gd = game_data();
        for &mid in &[
            MapId::Map0,
            MapId::Plan9,
            MapId::Plan11,
            MapId::Plan12,
            MapId::Plan13,
            MapId::Plan14,
        ] {
            let mut st = engine::new_game_with_map(20351001 + mid.idx() as u64, mid, gd, false);
            let mut hist = PublicHistoryTracker::new();
            let mut rng = GameRng::fast(9911 + mid.idx() as u64);

            for step in 0..70 {
                if st.over {
                    break;
                }
                let actor = engine::to_move(&st);
                let opts = engine::legal_options(&st, gd);

                if step == 1 || step == 6 || step == 25 || step == 55 {
                    let b1 = encode_batch_v21_slabs(
                        &[(&st, Some(&hist), opts.as_slice())],
                        false,
                        Some(64),
                        gd,
                    );
                    let mut st_p = st.clone();
                    let opp = 1 - (actor as usize);
                    rng.shuffle(&mut st_p.deck);
                    rng.shuffle(&mut st_p.final_deck);
                    rng.shuffle(&mut st_p.final_discard);
                    if let Some(ref mut ad) = st_p.action_draft {
                        rng.shuffle(&mut ad.pool);
                        rng.shuffle(&mut ad.packets[opp]);
                    }
                    if !st_p.players[opp].hand.is_empty()
                        && st_p.deck.len() >= st_p.players[opp].hand.len()
                    {
                        for hcard in &mut st_p.players[opp].hand {
                            if let Some(dcard) = st_p.deck.pop() {
                                let old = *hcard;
                                *hcard = dcard;
                                st_p.deck.insert(0, old);
                            }
                        }
                    }
                    if !st_p.players[opp].final_cards.is_empty() && !st_p.final_deck.is_empty() {
                        std::mem::swap(
                            &mut st_p.players[opp].final_cards[0],
                            &mut st_p.final_deck[0],
                        );
                    }
                    if !st_p.players[opp].stored_cards.is_empty() && !st_p.deck.is_empty() {
                        std::mem::swap(
                            &mut st_p.players[opp].stored_cards[0],
                            &mut st_p.deck[0],
                        );
                    }
                    st_p.rng = GameRng::fast(777_777 + step as u64);
                    let opts_p = engine::legal_options(&st_p, gd);
                    assert_eq!(opts, opts_p, "legal options changed on hidden perturbation!");
                    let b2 = encode_batch_v21_slabs(
                        &[(&st_p, Some(&hist), opts_p.as_slice())],
                        false,
                        Some(64),
                        gd,
                    );
                    assert_eq!(
                        b1.fp16_slab, b2.fp16_slab,
                        "fp16_slab leaked hidden info at step {step} map {mid:?}"
                    );
                    assert_eq!(b1.int_u8_slab, b2.int_u8_slab, "int_u8_slab leaked");
                    assert_eq!(b1.int_i16_slab, b2.int_i16_slab, "int_i16_slab leaked");
                    assert_eq!(b1.opt_fp16, b2.opt_fp16, "opt_fp16 leaked");
                    assert_eq!(b1.opt_i16_slab, b2.opt_i16_slab, "opt_i16_slab leaked");
                    assert_eq!(b1.opt_u8_slab, b2.opt_u8_slab, "opt_u8_slab leaked");
                    assert!(
                        b1.priv_sets.is_empty() && b1.priv_fp16_slab.is_empty(),
                        "priv slabs must be empty when privileged=false"
                    );
                }

                let idx = rng.randrange(opts.len());
                let pre = st.clone();
                engine::step_trusted(&mut st, &opts[idx], gd);
                hist.record_public_action(actor, &pre, &opts[idx], &st, gd);
            }
        }
    }

    #[test]
    fn v21_encode_into_bit_identical_overflow_and_zero_leak() {
        let gd = game_data();
        let mut states = Vec::new();
        let mut hists = Vec::new();
        let mut opt_vecs = Vec::new();
        for g in 0..20usize {
            let mut rng = GameRng::fast(20369900 + g as u64);
            let mut st = engine::new_game_with_map(20369900 + g as u64, MapId::Map0, gd, false);
            let mut hist = PublicHistoryTracker::new();
            for _ in 0..(12 + (g % 18)) {
                if st.over {
                    break;
                }
                let opts = engine::legal_options(&st, gd);
                if opts.is_empty() {
                    break;
                }
                let actor = engine::to_move(&st);
                let idx = rng.randrange(opts.len());
                let pre = st.clone();
                engine::step_trusted(&mut st, &opts[idx], gd);
                hist.record_public_action(actor, &pre, &opts[idx], &st, gd);
            }
            if !st.over {
                let opts = engine::legal_options(&st, gd);
                if !opts.is_empty() {
                    states.push(st);
                    hists.push(hist);
                    opt_vecs.push(opts);
                }
            }
        }
        assert!(states.len() >= 18, "need >= 18 states to exercise rayon path");
        let items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = states
            .iter()
            .zip(hists.iter())
            .zip(opt_vecs.iter())
            .map(|((s, h), o)| (s, Some(h), o.as_slice()))
            .collect();

        for &priv_flag in &[false, true] {
            let ref_batch = encode_batch_v21_slabs(&items, priv_flag, None, gd);
            let b = ref_batch.batch_size;
            let pk = ref_batch.pack_len;
            let m = ref_batch.total_options;
            // Pre-fill caller buffers with non-zero sentinels to verify zero stale leaks!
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
                priv_sets: if priv_flag { Some(&mut ps_buf) } else { None },
                priv_fp16_slab: if priv_flag { Some(&mut pfp_buf) } else { None },
            };
            let mut ob = PackedV21OptionBuffers {
                opt_fp16: &mut ofp16_buf,
                opt_i16_slab: &mut oi16_buf,
                opt_u8_slab: &mut ou8_buf,
                opt_counts: &mut ocnt_buf,
                opt_owner: &mut oown_buf,
            };
            let meta = encode_batch_v21_slabs_into(&items, priv_flag, None, gd, &mut sb, Some(&mut ob))
                .expect("into encode must succeed");
            assert_eq!(meta.batch_size, b);
            assert_eq!(meta.pack_len, pk);
            assert_eq!(meta.total_options, m);
            assert_eq!(meta.privileged, priv_flag);
            assert_eq!(&fp16_buf[..ref_batch.fp16_slab.len()], &ref_batch.fp16_slab[..]);
            assert_eq!(&u8_buf[..ref_batch.int_u8_slab.len()], &ref_batch.int_u8_slab[..]);
            assert_eq!(&i16_buf[..ref_batch.int_i16_slab.len()], &ref_batch.int_i16_slab[..]);
            assert_eq!(&ofp16_buf[..ref_batch.opt_fp16.len()], &ref_batch.opt_fp16[..]);
            assert_eq!(&oi16_buf[..ref_batch.opt_i16_slab.len()], &ref_batch.opt_i16_slab[..]);
            assert_eq!(&ou8_buf[..ref_batch.opt_u8_slab.len()], &ref_batch.opt_u8_slab[..]);
            assert_eq!(&ocnt_buf[..b], &ref_batch.opt_counts[..]);
            assert_eq!(&oown_buf[..m], &ref_batch.opt_owner[..]);
            if priv_flag {
                assert_eq!(&ps_buf[..ref_batch.priv_sets.len()], &ref_batch.priv_sets[..]);
                assert_eq!(&pfp_buf[..ref_batch.priv_fp16_slab.len()], &ref_batch.priv_fp16_slab[..]);
            } else {
                // Sentinels in priv buffers must remain 100% untouched when privileged=false
                assert!(ps_buf.iter().all(|&x| x == -999));
                assert!(pfp_buf.iter().all(|&x| x == 0xCAFE));
            }
        }

        // Verify idempotent option overflow refuses before mutating any state byte
        let mut fp16_tiny = vec![0x1234u16; 20 * fp16_state_stride(V::N_SET_SLOTS_2P)];
        let mut u8_tiny = vec![0x77u8; 20 * int_u8_stride(V::N_SET_SLOTS_2P)];
        let mut i16_tiny = vec![42i16; 20 * int_i16_stride(V::N_SET_SLOTS_2P)];
        let mut ofp16_tiny = vec![0u16; 2 * OPT_NUMBERS_V21];
        let mut oi16_tiny = vec![0i16; 2 * OPT_I16_STRIDE];
        let mut ou8_tiny = vec![0u8; 2 * OPT_U8_STRIDE];
        let mut ocnt_tiny = vec![0i32; 20];
        let mut oown_tiny = vec![0i32; 2];
        let mut sb = PackedV21StateBuffers {
            fp16_slab: &mut fp16_tiny,
            int_u8_slab: &mut u8_tiny,
            int_i16_slab: &mut i16_tiny,
            priv_sets: None,
            priv_fp16_slab: None,
        };
        let mut ob = PackedV21OptionBuffers {
            opt_fp16: &mut ofp16_tiny,
            opt_i16_slab: &mut oi16_tiny,
            opt_u8_slab: &mut ou8_tiny,
            opt_counts: &mut ocnt_tiny,
            opt_owner: &mut oown_tiny,
        };
        let err = encode_batch_v21_slabs_into(&items, false, None, gd, &mut sb, Some(&mut ob))
            .unwrap_err();
        assert!(err.contains("M="), "overflow err must report M=: {err}");
        assert!(fp16_tiny.iter().all(|&x| x == 0x1234), "must not mutate state on overflow");
        assert!(u8_tiny.iter().all(|&x| x == 0x77));
        assert!(i16_tiny.iter().all(|&x| x == 42));
    }

    #[test]
    fn test_v21_reptile_house_cap5_spatial_cache() {
        let gd = game_data();
        let mut st = engine::new_game(20373102, gd, false);
        for _ in 0..40 {
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let me = engine::to_move(&st) as usize;
        let bits = &gd.map(st.players[me].zoo.map_id).bits;
        let rh_cell = (0..V::N_CELLS)
            .find(|&i| (bits.plain_mask & (1u64 << i)) != 0)
            .expect("plain cell");
        st.players[me].zoo.buildings.clear();
        st.players[me].zoo.cell_owner = [arknova_core::ids::CellId::INVALID; V::N_CELLS];
        st.players[me].zoo.buildings.push(arknova_core::hex::Building {
            id: 0,
            kind: BuildingKind::ReptileHouse,
            size: 5,
            cells: 1u64 << rh_cell,
            occupied: false,
            used: 2,
            name: CardId::NONE,
            extra_size: 0,
        });
        st.players[me].zoo.cell_owner[rh_cell] = 0;
        st.players[me].zoo.sync_masks(bits);

        let c_u2 = PlayerSpatialCache::build(&st.players[me], gd);
        assert_eq!(c_u2.reptile_rem, 3, "used=2/5 must leave reptile_rem=3 (not 5)");

        st.players[me].zoo.buildings[0].used = 3;
        let c_u3 = PlayerSpatialCache::build(&st.players[me], gd);
        assert_eq!(c_u3.reptile_rem, 2, "used=3/5 must leave reptile_rem=2");

        st.players[me].zoo.buildings[0].used = 5;
        let c_u5 = PlayerSpatialCache::build(&st.players[me], gd);
        assert_eq!(c_u5.reptile_rem, 0, "used=5/5 must leave reptile_rem=0 (full!)");
    }
}
