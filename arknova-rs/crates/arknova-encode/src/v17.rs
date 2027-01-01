//! Pure-Rust zero-copy `v17` feature encoder matching `arknova/rl/encode.py` (VERSION=17) bit-for-bit.

use crate::vocab as V;
use arknova_core::data::{AnimalReq, EndgameScoringSpec, GameData};
use arknova_core::effects as E;
use arknova_core::hex::{Building, DIRS};
use arknova_core::ids::{
    ActionCardVariant, ActionKind, BonusTile, BuildingKind, CardId, CardType, CellId, Continent,
    Icon, LastAction, MapId, PlacementBonus, Terrain, TokenKind, University, N_PLAYERS,
};
use std::sync::OnceLock;
use arknova_core::scoring;
use arknova_core::sponsors;
use arknova_core::state::{
    ActionKey, AnimalHousing, AnimalPlayVerb, BreakIncomeItem, BuildVerb, CardTokenVal, Frame,
    GameState, Player, ProjectPayment, ProjectSlotOwner, ProjectTarget, ProjectVerb,
};
use arknova_core::tables as T;
use rayon::prelude::*;

#[derive(Copy, Clone, Debug)]
pub struct EncodeConfig {
    pub max_seats: usize,
    pub privileged: bool,
    pub compact_option_cells: bool,
    pub omit_option_effects: bool,
    pub v18_housing: bool,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: false,
        }
    }
}

impl EncodeConfig {
    #[inline]
    /// Exact starting index of per-seat `map_onehot` (`max_seats * 25` floats) inside `scalars`.
    /// Verified 100% identical to `encode.py` (`PLAYER_SCALAR_WIDTH * max_seats + ... + 27`).
    pub const fn map_onehot_scalar_offset(self) -> usize {
        self.max_seats * V::PLAYER_SCALAR_WIDTH
            + self.max_seats // active seats
            + 5              // break_pos, donations, deck, final_turns, stack
            + self.max_seats // end_by
            + 5              // partner_zoos_available
            + 3              // universities_available
            + 6              // animal universities (University::ANIMAL = 6)
            + 3 * 15         // bonus_tiles at spaces 5, 8, 15 (3 * 15 = 45)
            + 27             // frame_numbers (14) + frame_flags (13)
    }

    pub const fn total_scalars(self) -> usize {
        if self.max_seats == 2 {
            V::TOTAL_SCALARS_2P
        } else {
            V::TOTAL_SCALARS_4P
        }
    }

    #[inline]
    pub const fn n_set_slots(self) -> usize {
        if self.max_seats == 2 {
            V::N_SET_SLOTS_2P
        } else {
            V::N_SET_SLOTS_4P
        }
    }

    #[inline]
    pub const fn option_cell_stride(self) -> usize {
        if self.compact_option_cells {
            V::MAX_OPTION_CELLS
        } else {
            V::N_CELLS
        }
    }

    #[inline]
    pub const fn set_extra_stride(self) -> usize {
        if self.v18_housing {
            V::SET_EXTRA + 5
        } else {
            V::SET_EXTRA
        }
    }

    #[inline]
    pub const fn cell_feature_stride(self) -> usize {
        if self.v18_housing {
            V::CELL_FEATURES + 2
        } else {
            V::CELL_FEATURES
        }
    }

    #[inline]
    pub const fn set_extra_stride_v20(self, enc_v20: bool) -> usize {
        if enc_v20 {
            V::SET_EXTRA_V20
        } else {
            self.set_extra_stride()
        }
    }

    #[inline]
    pub const fn cell_feature_stride_v20(self, enc_v20: bool) -> usize {
        if enc_v20 {
            V::MAP_DYN_V20
        } else {
            self.cell_feature_stride()
        }
    }

    #[inline]
    pub const fn option_numbers_stride_v20(self, enc_v20: bool) -> usize {
        if enc_v20 {
            V::OPT_NUMBERS_V20
        } else {
            V::OPTION_NUMBERS
        }
    }
}

/// Contiguous collated batch ready for zero-copy handoff to NumPy / PyTorch ROCm.
#[derive(Clone, Debug)]
pub struct EncodedBatch {
    pub batch_size: usize,
    pub total_options: usize,
    pub config: EncodeConfig,
    pub pack_len: usize,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub sets: Vec<i16>,
    pub set_extras: Vec<f32>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub priv_sets: Vec<i16>,
    pub priv_positions: Vec<f32>,
    pub priv_scalars: Vec<f32>,
    pub option_words: Vec<i16>,
    pub option_cards: Vec<i16>,
    pub option_numbers: Vec<f32>,
    pub option_cells: Vec<u8>,
    pub option_slots: Vec<i16>,
    pub counts: Vec<i32>,
    pub owner: Vec<i64>,
}

/// `EncodedBatch` extended with opt-in `v20` side features (`enc_v20=true` uses v20 strides
/// on `set_extras` [18], `maps_dyn` [21], `option_numbers` [34] and populates `v20_global` [70]).
#[derive(Clone, Debug)]
pub struct EncodedBatchV20 {
    pub base: EncodedBatch,
    pub enc_v20: bool,
    pub v20_global: Vec<f32>,
}

// Set slice starts (identical for 2p and 4p in `encode.py:115-126`)
const SLICE_HAND: usize = 0; // len 24
const SLICE_ZOO: usize = 24; // len 48
const SLICE_OTHER_ZOO: usize = 72; // len 48
pub(crate) const SLICE_DISPLAY: usize = 120; // len 6
const SLICE_PROJECTS: usize = 126; // len 12
const SLICE_FINAL: usize = 138; // len 5
const SLICE_OTHER_KNOWN: usize = 143; // len 24
const SLICE_STORED: usize = 167; // len 3 (Plan 11 Caves stored_cards)

/// Slice-kind sentinel written into `packed_slot_kind` for trailing padding positions.
pub const PACKED_SLOT_KIND_PAD: u8 = 8;

/// Exact 13-bucket `act_build` option category (`0..=12`), bit-identical to `model.py:549`.
#[inline]
pub fn option_build_cat(opt: &ActionKey) -> u8 {
    match *opt {
        ActionKey::Build {
            verb: BuildVerb::Build | BuildVerb::Engineer | BuildVerb::BuildExtra,
            kind,
            size,
            ..
        } => match kind {
            BuildingKind::Pavilion => 0,
            BuildingKind::Kiosk => 1,
            BuildingKind::Enclosure => 1 + size.clamp(1, 5),
            BuildingKind::PettingZoo => 7,
            BuildingKind::SmallAquarium => 8,
            BuildingKind::LargeAquarium => 9,
            BuildingKind::ReptileHouse => 10,
            BuildingKind::Aviary => 11,
            _ => 12,
        },
        _ => 12,
    }
}

#[inline]
pub(crate) fn action_kind_word_id(a: ActionKind) -> i16 {
    match a {
        ActionKind::Cards => V::word_id("cards"),
        ActionKind::Build => V::WORD_BUILD,
        ActionKind::Animals => V::word_id("animals"),
        ActionKind::Association => V::word_id("association"),
        ActionKind::Sponsors => V::word_id("sponsors"),
    }
}

#[inline]
pub(crate) fn build_verb_word_id(v: BuildVerb) -> i16 {
    match v {
        BuildVerb::Build => V::WORD_BUILD,
        BuildVerb::Engineer => V::WORD_ENGINEER,
        BuildVerb::BuildExtra => V::WORD_BUILD_EXTRA,
        BuildVerb::Place => V::word_id("place"),
    }
}

#[inline]
pub(crate) fn building_kind_word_id(k: BuildingKind) -> i16 {
    match k {
        BuildingKind::Enclosure => V::word_id("enclosure"),
        BuildingKind::Kiosk => V::word_id("kiosk"),
        BuildingKind::Pavilion => V::word_id("pavilion"),
        BuildingKind::PettingZoo => V::word_id("petting_zoo"),
        BuildingKind::ReptileHouse => V::word_id("reptile_house"),
        BuildingKind::Aviary => V::word_id("aviary"),
        BuildingKind::SmallAquarium => V::word_id("small_aquarium"),
        BuildingKind::LargeAquarium => V::word_id("large_aquarium"),
        BuildingKind::Unique => V::word_id("unique"),
        BuildingKind::Tunnel => V::word_id("tunnel"),
        BuildingKind::Removed => V::word_id("removed"),
    }
}

#[inline]
pub(crate) fn project_verb_word_id(v: ProjectVerb) -> i16 {
    match v {
        ProjectVerb::Support => V::word_id("support"),
        ProjectVerb::PlayProject => V::word_id("play_project"),
        ProjectVerb::PlayProjectDisplay => V::word_id("play_project_display"),
        ProjectVerb::Release => V::word_id("release"),
        ProjectVerb::PlayRelease => V::word_id("play_release"),
        ProjectVerb::PlayReleaseDisplay => V::word_id("play_release_display"),
    }
}

#[inline]
pub(crate) fn animal_play_verb_word_id(v: AnimalPlayVerb) -> i16 {
    match v {
        AnimalPlayVerb::Play => V::word_id("play"),
        AnimalPlayVerb::PlayDisplay => V::word_id("play_display"),
        AnimalPlayVerb::AquariumPlay => V::word_id("aquarium_play"),
        AnimalPlayVerb::AquariumPlayDisplay => V::word_id("aquarium_play_display"),
    }
}

#[inline]
pub(crate) fn continent_word_id(c: Continent) -> i16 {
    match c {
        Continent::Africa => V::word_id("africa"),
        Continent::Americas => V::word_id("americas"),
        Continent::Asia => V::word_id("asia"),
        Continent::Australia => V::word_id("australia"),
        Continent::Europe => V::word_id("europe"),
    }
}

const PRIV_OTHER_HAND: usize = 0; // len 24
const PRIV_OTHER_FINAL: usize = 24; // len 2
const PRIV_DECK_NEXT: usize = 26; // len 12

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

const HELD_TRACK_TILES: [BonusTile; 4] = [
    BonusTile::Sponsor,
    BonusTile::IgnoreAnimalRequirements3,
    BonusTile::BaseProjectRequirementIcon1,
    BonusTile::ExtraShift1,
];

#[inline]
fn div_f32(num: i32, den: i32) -> f32 {
    ((num as f64) / (den as f64)) as f32
}

#[inline]
fn div_usize_f32(num: usize, den: usize) -> f32 {
    ((num as f64) / (den as f64)) as f32
}

#[inline]
fn building_kind_idx(bk: BuildingKind) -> usize {
    match bk {
        BuildingKind::Enclosure => 0,
        BuildingKind::Kiosk => 1,
        BuildingKind::Pavilion => 2,
        BuildingKind::PettingZoo => 3,
        BuildingKind::ReptileHouse => 4,
        BuildingKind::Aviary => 5,
        BuildingKind::SmallAquarium => 6,
        BuildingKind::LargeAquarium => 7,
        BuildingKind::Unique | BuildingKind::Tunnel | BuildingKind::Removed => 8,
    }
}

#[inline]
fn tank_alloc_idx(bk: BuildingKind) -> usize {
    match bk {
        BuildingKind::SmallAquarium => 0,
        BuildingKind::LargeAquarium => 1,
        BuildingKind::Tunnel => 2,
        BuildingKind::ReptileHouse => 3,
        BuildingKind::Aviary => 4,
        BuildingKind::PettingZoo => 5,
        _ => panic!("unexpected tank kind {bk:?}"),
    }
}

#[inline]
fn icon_to_continent(ic: Icon) -> Option<Continent> {
    match ic {
        Icon::Africa => Some(Continent::Africa),
        Icon::Americas => Some(Continent::Americas),
        Icon::Asia => Some(Continent::Asia),
        Icon::Australia => Some(Continent::Australia),
        Icon::Europe => Some(Continent::Europe),
        _ => None,
    }
}

/// Exact match to `cards.marine_requirements(me, card, anim_up) == []`.
fn meets_marine_animal_reqs(
    player: &Player,
    card_id: CardId,
    icons: &[u8; Icon::COUNT],
    anim_up: bool,
    data: &GameData,
) -> bool {
    let card = data.card(card_id);
    if card.animal_reqs.is_empty() {
        return true;
    }
    let mut used_icons = [0u8; Icon::COUNT];
    let mut used_unis = 0usize;
    let n_unis = player.universities.len();
    for &req in &card.animal_reqs {
        let met = match req {
            AnimalReq::PartnerZoo => card
                .tags
                .iter()
                .any(|&t| icon_to_continent(t).is_some_and(|c| player.partner_zoos.contains(&c))),
            AnimalReq::AnimalsII => anim_up,
            AnimalReq::Reputation3 => player.reputation >= 3,
            AnimalReq::University => {
                let ok = n_unis > used_unis;
                used_unis += 1;
                ok
            }
            AnimalReq::Icon(ic) => {
                let idx = ic.idx();
                let ok = icons[idx] > used_icons[idx];
                used_icons[idx] += 1;
                ok
            }
        };
        if !met {
            return false;
        }
    }
    true
}

fn write_player_scalars(player: &Player, icons: &[u8; Icon::COUNT], data: &GameData, out: &mut [f32]) {
    debug_assert_eq!(out.len(), V::PLAYER_SCALAR_WIDTH);
    let mut pos = 0usize;
    out[pos] = div_f32(player.money, 50);
    pos += 1;
    out[pos] = div_f32(player.appeal, 100);
    pos += 1;
    out[pos] = div_f32(player.conservation, 40);
    pos += 1;
    out[pos] = div_f32(player.reputation, 15);
    pos += 1;
    out[pos] = div_f32(player.xtokens, 5);
    pos += 1;
    out[pos] = div_f32(player.workers as i32, 4);
    pos += 1;
    out[pos] = div_f32(player.active_workers() as i32, 4);
    pos += 1;
    out[pos] = div_usize_f32(player.hand.len(), 10);
    pos += 1;
    out[pos] = div_usize_f32(player.projects_supported(), 7);
    pos += 1;
    out[pos] = div_f32(player.victory_points(), 100);
    pos += 1;

    let has_slots = !player.slots.is_empty();
    for action in ActionKind::ALL {
        out[pos] = if player.is_upgraded(action) { 1.0 } else { 0.0 };
        pos += 1;
        out[pos] = if has_slots {
            div_f32(player.action_power(action, data), 5)
        } else {
            0.0
        };
        pos += 1;
        let toks = &player.action_tokens[action.idx()];
        let (mut v, mut c, mut m) = (0i32, 0i32, 0i32);
        for &t in toks {
            match t {
                TokenKind::Venom => v += 1,
                TokenKind::Constriction => c += 1,
                TokenKind::Multiplier => m += 1,
            }
        }
        out[pos] = v as f32;
        out[pos + 1] = c as f32;
        out[pos + 2] = m as f32;
        pos += 3;
    }

    for cont in Continent::ALL {
        out[pos] = if player.partner_zoos.contains(&cont) {
            1.0
        } else {
            0.0
        };
        pos += 1;
    }

    for uni in University::ALL_MARINE {
        out[pos] = if player.universities.contains(&uni) {
            1.0
        } else {
            0.0
        };
        pos += 1;
    }

    for &tok in &player.tokens {
        out[pos] = if tok { 1.0 } else { 0.0 };
        pos += 1;
    }

    for &cnt in icons {
        out[pos] = div_f32(cnt as i32, 5);
        pos += 1;
    }

    let mut kinds = [0i32; 9];
    let mut empty = [0i32; 5];
    let mut sa_load = 0i32;
    let mut la_load = 0i32;
    let mut tn_load = 0i32;
    for b in &player.zoo.buildings {
        kinds[building_kind_idx(b.kind)] += 1;
        match b.kind {
            BuildingKind::Enclosure if !b.occupied => {
                empty[(b.size.min(5) as usize) - 1] += 1;
            }
            BuildingKind::SmallAquarium => sa_load = b.used as i32,
            BuildingKind::LargeAquarium => la_load = b.used as i32,
            BuildingKind::Tunnel => tn_load = b.used as i32,
            _ => {}
        }
    }
    for &k in &kinds {
        out[pos] = div_f32(k, 5);
        pos += 1;
    }
    for &e in &empty {
        out[pos] = e as f32;
        pos += 1;
    }
    out[pos] = div_f32(sa_load, 2);
    out[pos + 1] = div_f32(la_load, 5);
    out[pos + 2] = div_f32(tn_load, 2);
    out[pos + 3] = div_usize_f32(player.zoo.occupied_cell_count(), V::N_CELLS);
    pos += 4;

    for tile in HELD_TRACK_TILES {
        out[pos] = if player.has_track_tile(tile) {
            1.0
        } else {
            0.0
        };
        pos += 1;
    }
    out[pos] = div_usize_f32(player.hand_limit(), 6);
    out[pos + 1] = div_usize_f32(player.stored_cards.len(), 3);
    pos += 2;
    for cont in Continent::ALL {
        out[pos] = if player.has_claimed_continent(cont) {
            1.0
        } else {
            0.0
        };
        pos += 1;
    }
    debug_assert_eq!(pos, V::PLAYER_SCALAR_WIDTH);
}

fn write_frame_scalars(frame: &Frame, nums: &mut [f32], flags: &mut [f32]) {
    // FRAME_NUMBERS:
    // 0:budget, 1:count, 2:discard, 3:draw, 4:drawn, 5:left, 6:limit,
    // 7:played, 8:remaining, 9:strength, 10:space, 11:snap_count, 12:cost, 13:terrain
    // FRAME_FLAGS:
    // 0:all_small, 1:donated, 2:engineer_used, 3:may_snap, 4:normal_done, 5:side2,
    // 6:upgraded, 7:optional, 8:extra_done, 9:extra_used, 10:coupon, 11:mandatory, 12:free_people
    match *frame {
        Frame::ActBuild {
            budget,
            terrain,
            upgraded,
            normal_done,
            engineer_used,
            extra_done,
            ..
        } => {
            nums[0] = div_f32(budget, 5);
            nums[13] = div_f32(terrain, 5);
            flags[2] = f32::from(engineer_used);
            flags[4] = f32::from(normal_done);
            flags[6] = f32::from(upgraded);
            flags[8] = f32::from(extra_done);
        }
        Frame::ActCards {
            draw,
            discard,
            drawn,
            snap_count,
            may_snap,
            upgraded,
            ..
        } => {
            nums[2] = div_usize_f32(discard, 5);
            nums[3] = div_usize_f32(draw, 5);
            nums[4] = div_usize_f32(drawn, 5);
            nums[11] = div_f32(snap_count as i32, 5);
            flags[3] = f32::from(may_snap);
            flags[6] = f32::from(upgraded);
        }
        Frame::CardsVariantClever { cost, .. } => {
            nums[12] = div_f32(cost, 5);
        }
        Frame::ActAssociation {
            strength,
            remaining,
            donated,
            side2,
            ..
        } => {
            nums[8] = div_f32(remaining, 5);
            nums[9] = div_f32(strength, 5);
            flags[1] = f32::from(donated);
            flags[5] = f32::from(side2);
        }
        Frame::ActAnimals {
            remaining,
            played,
            strength,
            all_small,
            upgraded,
            ..
        } => {
            nums[7] = div_usize_f32(played, 5);
            nums[8] = div_f32(remaining, 5);
            nums[9] = div_f32(strength, 5);
            flags[0] = f32::from(all_small);
            flags[6] = f32::from(upgraded);
        }
        Frame::ActSponsors {
            strength,
            budget,
            played,
            upgraded,
            extra_used,
            coupon,
            ..
        }
        | Frame::SponsorsMode {
            strength,
            budget,
            played,
            upgraded,
            extra_used,
            coupon,
            ..
        }
        | Frame::SponsorsExtraBefore {
            strength,
            budget,
            played,
            upgraded,
            extra_used,
            coupon,
            ..
        }
        | Frame::SponsorsExtraAfter {
            strength,
            budget,
            played,
            upgraded,
            extra_used,
            coupon,
            ..
        } => {
            nums[0] = div_f32(budget, 5);
            nums[7] = div_usize_f32(played, 5);
            nums[9] = div_f32(strength, 5);
            flags[6] = f32::from(upgraded);
            flags[9] = f32::from(extra_used);
            flags[10] = f32::from(coupon);
        }
        Frame::ConservationTile { space, .. } => {
            nums[10] = div_f32(space, 5);
        }
        Frame::DiscardHand { count, limit, .. } => {
            if let Some(lim) = limit {
                // Python starts with no `count` (encodes 0), then `data.get("count", 1) - 1` -> 0, -1, -2...
                // Rust starts at `count = 1`, then 0, -1, -2..., so `count.min(0)` matches Python bit-for-bit!
                nums[1] = div_f32(count.min(0), 5);
                nums[6] = div_usize_f32(lim, 5);
            } else {
                nums[1] = div_f32(count, 5);
            }
        }
        Frame::ExtraAction { optional, .. } => {
            flags[7] = f32::from(optional);
        }
        Frame::FreeBuild { left, .. }
        | Frame::AbSun { left, .. }
        | Frame::AbPouch { left, .. }
        | Frame::MarineDigging { left, .. }
        | Frame::MapRescueDigging { left, .. } => {
            nums[5] = div_f32(left, 5);
        }
        Frame::PaidSponsor { free_people, .. } => {
            flags[12] = f32::from(free_people);
        }
        Frame::AbSnap {
            left, mandatory, ..
        } => {
            nums[5] = div_f32(left, 5);
            flags[11] = f32::from(mandatory);
        }
        Frame::AbPick { count, .. }
        | Frame::MarineAdapt { count, .. }
        | Frame::MarineGlide { count, .. }
        | Frame::MarineHunterProof { count, .. }
        | Frame::MarinePouch { count, .. }
        | Frame::MarineSharkAttack { count, .. } => {
            nums[1] = div_usize_f32(count, 5);
        }
        _ => {}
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
        // Official rules & Marine Worlds exact rule (`animals.rs`): Reptile House capacity is 5 (`b.size`)!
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

#[inline]
fn write_project_v20_tiers(
    state: &GameState,
    cid: CardId,
    me_idx: usize,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), 9);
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

fn write_build_option_v20(
    state: &GameState,
    frame: &Frame,
    opt: &ActionKey,
    data: &GameData,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), V::OPT_NUMBERS_V20 - V::OPTION_NUMBERS);
    out.fill(0.0);
    // Additive v20 option extensions at n_full[27..34] (out[12..19]), keeping [0..15] 100% bit-identical to v17/v18:
    // - [27..33] (out[12..18]): 6-dim one-hot for Marine Worlds animal universities (AnimalBird=3..=AnimalSeaAnimal=8).
    // - [33]     (out[18]):     ProjectSupport extra_workers / 3.0 (fixes release.is_some() early-return dropping extra_workers).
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
                            let terr = (mask & (bits.water_mask | bits.rock_mask)).count_ones() as i32;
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

/// Encode the `V20_GLOBAL_DIM = 70` purely public side-feature vector for one state.
/// Never mutates legacy `scalars` (493d) so `4.5B`'s `input_norm` RMS denominator stays untouched.
pub fn encode_v20_global(state: &GameState, _data: &GameData, out: &mut [f32]) {
    debug_assert_eq!(out.len(), V::V20_GLOBAL_DIM);
    out.fill(0.0);
    let frame = state
        .stack
        .last()
        .expect("empty stack in encode_v20_global");
    let me_idx = frame.player() as usize;
    let opp_idx = 1 - me_idx;
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];

    // [0..8]: Association board workers_out[4] for me & opp
    for i in 0..4 {
        out[i] = (me.workers_out[i] as f32) / 2.0;
        out[4 + i] = (opp.workers_out[i] as f32) / 2.0;
    }

    // [8..20]: Special-enclosure (used/cap, rem/cap) for PettingZoo(3), ReptileHouse(5), Aviary(5)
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

    // [20..30]: Omitted player mechanics (100% public counts) for me & opp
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

    // [30..36]: opp can_take_university for all 6 University::ANIMAL (100% public)
    for (i, &uni) in University::ANIMAL.iter().enumerate() {
        out[30 + i] = f32::from(E::can_take_university(state, opp_idx as u8, uni, false));
    }

    // [36..40]: Global game-state flags
    out[36] = f32::from(state.final_card_discarded);
    out[37] = f32::from(state.break_by == Some(me_idx as u8));
    out[38] = f32::from(state.break_by == Some(opp_idx as u8));
    out[39] = f32::from(state.break_by.is_none());

    // [40..70]: ALL 15 BonusTiles for me [40..55] and opp [55..70]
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

fn write_map_dyn(player: &Player, data: &GameData, cell_f: usize, out: &mut [u8]) {
    debug_assert_eq!(out.len(), V::N_CELLS * cell_f);
    let enc_v20 = cell_f >= V::MAP_DYN_V20;
    let dir_nbrs = if enc_v20 {
        Some(dir_nbrs_for_map(player.zoo.map_id, data))
    } else {
        None
    };
    let mut bldg_anim_cnt = [0u8; 64];
    let mut bldg_anim_appeal = [0u16; 64];
    if cell_f > V::CELL_FEATURES {
        for &(cid, bid, _) in &player.housing {
            let bi = bid as usize;
            if bi < 64 {
                bldg_anim_cnt[bi] = bldg_anim_cnt[bi].saturating_add(1);
                let ap = data.card(cid).appeal.max(0) as u16;
                bldg_anim_appeal[bi] = bldg_anim_appeal[bi].saturating_add(ap);
            }
        }
    }
    for b in &player.zoo.buildings {
        if b.cells == 0 {
            continue;
        }
        let kind = building_kind_idx(b.kind);
        let sz = b.size;
        let occ = u8::from(b.occupied || b.used > 0);
        let bi = b.id as usize;
        let (acnt, aap) = if cell_f > V::CELL_FEATURES && bi < 64 {
            (bldg_anim_cnt[bi], (bldg_anim_appeal[bi] / 2).min(255) as u8)
        } else {
            (0, 0)
        };
        let (used_cap, rem_cap) = if enc_v20 {
            building_used_and_rem(b)
        } else {
            (0, 0)
        };
        let mut m = b.cells;
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            m &= m - 1;
            let row = ci * cell_f;
            out[row + kind] = 1;
            out[row + V::CELL_FEATURES - 2] = sz;
            out[row + V::CELL_FEATURES - 1] = occ;
            if cell_f > V::CELL_FEATURES {
                out[row + V::CELL_FEATURES] = acnt;
                out[row + V::CELL_FEATURES + 1] = aap;
            }
            if let Some(dn) = dir_nbrs {
                out[row + V::CELL_FEATURES_V18] = rem_cap;
                out[row + V::CELL_FEATURES_V18 + 1] = used_cap;
                let nbrs = &dn[ci];
                for d in 0..6 {
                    let nb = nbrs[d];
                    if nb < V::N_CELLS as u8 && (b.cells & (1u64 << nb)) != 0 {
                        out[row + V::CELL_FEATURES_V18 + 2 + d] = 1;
                    }
                }
            }
        }
    }
}

fn write_cells(mask: u64, compact: bool, out: &mut [u8], n_cell: &mut usize) {
    let mut m = mask;
    if compact {
        while m != 0 && *n_cell < V::MAX_OPTION_CELLS {
            let ci = m.trailing_zeros() as u8;
            m &= m - 1;
            out[*n_cell] = ci;
            *n_cell += 1;
        }
    } else {
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            m &= m - 1;
            out[ci] = 1;
        }
    }
}

/// Push a single option key into the flat row slices (`words[3]`, `cards[5]`, `numbers[15]`, `cells`).
/// Exact match to `encode.py:_option_rows`.
#[allow(clippy::too_many_arguments)]
fn encode_option_row(
    state: &GameState,
    frame: &Frame,
    opt: &ActionKey,
    compact_cells: bool,
    enc_v20: bool,
    words: &mut [i16],
    cards: &mut [i16],
    numbers: &mut [f32],
    cells: &mut [u8],
) {
    if compact_cells {
        cells.fill(V::N_CELLS as u8);
    }
    let fplayer = frame.player();
    let player = &state.players[fplayer as usize];
    let buildings = &player.zoo.buildings;

    let mut n_args = 0usize;
    let mut n_cards = 0usize;
    let mut n_numbers = 0usize;
    let mut n_cell = 0usize;

    let push_word = |w: i16, n_args: &mut usize, words: &mut [i16]| {
        if *n_args < V::OPTION_ARGS {
            *n_args += 1;
            words[*n_args] = w;
        }
    };
    let push_card = |c: CardId, n_cards: &mut usize, cards: &mut [i16]| {
        if !c.is_none() && *n_cards < V::OPTION_CARDS {
            cards[*n_cards] = c.0 as i16;
            *n_cards += 1;
        }
    };
    let push_num = |val: i32, n_numbers: &mut usize, numbers: &mut [f32]| {
        if *n_numbers < V::OPTION_NUMBERS - 2 {
            numbers[*n_numbers] = div_f32(val + 1, 5);
            *n_numbers += 1;
        }
    };
    let push_folder_card = |folder: u8, n_cards: &mut usize, cards: &mut [i16]| {
        if let Some(Some(cid)) = state.display.get(folder as usize) {
            push_card(*cid, n_cards, cards);
        }
    };

    match opt {
        ActionKey::DraftPick(v) => {
            words[0] = V::word_id("draft");
            push_word(V::word_id(v.as_str()), &mut n_args, words);
        }
        ActionKey::DraftFinal(a, b) => {
            words[0] = V::word_id("draft");
            push_word(V::word_id(a.as_str()), &mut n_args, words);
            push_word(V::word_id(b.as_str()), &mut n_args, words);
        }
        ActionKey::Keep(cs) => {
            words[0] = V::word_id("keep");
            for &c in cs {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::Act { action, x, discard } => {
            words[0] = V::WORD_ACT;
            push_word(action_kind_word_id(*action), &mut n_args, words);
            push_num(*x, &mut n_numbers, numbers);
            if let Some(c) = *discard {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::XToken(a) => {
            words[0] = V::WORD_XTOKEN;
            push_word(action_kind_word_id(*a), &mut n_args, words);
        }
        ActionKey::UseTrackTile(t) => {
            words[0] = V::word_id("use_track_tile");
            push_word(V::word_id(t.as_str()), &mut n_args, words);
        }
        ActionKey::Skip => words[0] = V::word_id("skip"),
        ActionKey::Done => words[0] = V::word_id("done"),
        ActionKey::Repeat => words[0] = V::word_id("repeat"),
        ActionKey::Pay => words[0] = V::word_id("pay"),
        ActionKey::Build {
            verb,
            kind,
            size,
            cells: mask,
        } => {
            words[0] = build_verb_word_id(*verb);
            push_word(building_kind_word_id(*kind), &mut n_args, words);
            push_num(*size as i32, &mut n_numbers, numbers);
            write_cells(*mask, compact_cells, cells, &mut n_cell);
        }
        ActionKey::Deck => words[0] = V::word_id("deck"),
        ActionKey::Display(i) => {
            words[0] = V::word_id("display");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::Snap(i) => {
            words[0] = V::word_id("snap");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::SnapTwo(i, j) => {
            words[0] = V::word_id("snap_two");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
            push_folder_card(*j, &mut n_cards, cards);
            push_num(*j as i32, &mut n_numbers, numbers);
        }
        ActionKey::TakeFolder(i) => {
            words[0] = V::word_id("take");
            if matches!(frame, Frame::AbSnap { .. }) {
                push_folder_card(*i, &mut n_cards, cards);
            }
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::TakeCard(c) => {
            words[0] = V::word_id("take");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::Replenish => words[0] = V::word_id("replenish"),
        ActionKey::Clever(a) => {
            words[0] = V::word_id("clever");
            push_word(action_kind_word_id(*a), &mut n_args, words);
        }
        ActionKey::Upgrade(a) => {
            words[0] = V::word_id("upgrade");
            push_word(action_kind_word_id(*a), &mut n_args, words);
        }
        ActionKey::Worker => words[0] = V::word_id("worker"),
        ActionKey::Money => words[0] = V::word_id("money"),
        ActionKey::Appeal => words[0] = V::word_id("appeal"),
        ActionKey::Tile(t) => {
            words[0] = V::word_id("tile");
            push_word(V::word_id(t.as_str()), &mut n_args, words);
        }
        ActionKey::Multiplier(a) => {
            words[0] = V::word_id("multiplier");
            push_word(action_kind_word_id(*a), &mut n_args, words);
        }
        ActionKey::DiscardFinal(c) => {
            words[0] = V::word_id("discard_final");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::Discard(c) => {
            words[0] = V::word_id("discard");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::AssocReputation { extra_workers } => {
            words[0] = V::word_id("reputation");
            if *extra_workers > 0 {
                push_word(V::word_id("extra_workers"), &mut n_args, words);
                push_num(*extra_workers as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::PartnerZoo {
            continent,
            extra_workers,
        } => {
            words[0] = V::word_id("partner_zoo");
            push_word(continent_word_id(*continent), &mut n_args, words);
            if *extra_workers > 0 {
                push_word(V::word_id("extra_workers"), &mut n_args, words);
                push_num(*extra_workers as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::University { uni, extra_workers } => {
            words[0] = V::word_id("university");
            if uni.is_animal() {
                // "animal:bird" -> partition(":") -> head="animal", tail="bird" (not a card) -> WORD_ANIMAL
                push_word(V::WORD_ANIMAL, &mut n_args, words);
            } else {
                push_word(V::word_id(uni.as_str()), &mut n_args, words);
            }
            if *extra_workers > 0 {
                push_word(V::word_id("extra_workers"), &mut n_args, words);
                push_num(*extra_workers as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::HireWorker { extra_workers } => {
            words[0] = V::word_id("hire_worker");
            if *extra_workers > 0 {
                push_word(V::word_id("extra_workers"), &mut n_args, words);
                push_num(*extra_workers as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::Determination => words[0] = V::word_id("determination"),
        ActionKey::Donate => words[0] = V::word_id("donate"),
        ActionKey::TakeCardInstead => words[0] = V::word_id("take_card_instead"),
        ActionKey::ProjectSupport {
            verb,
            target,
            pos,
            token,
            payments,
            release,
            extra_workers,
        } => {
            let vstr = verb.as_str();
            words[0] = project_verb_word_id(*verb);
            if vstr == "support" && payments.contains(&ProjectPayment::TrackTile) {
                numbers[V::OPTION_NUMBERS - 1] = 1.0;
            }
            let is_rel_verb = matches!(vstr, "release" | "play_release" | "play_release_display");
            if is_rel_verb {
                if let Some(rel) = release {
                    // allocations = ((), rel.alloc), key = key[:5] (drops (ord, alloc) and extra_workers)
                    for &(bid, amount) in &rel.alloc {
                        let tidx = tank_alloc_idx(buildings[bid as usize].kind);
                        numbers[7 + tidx] = div_f32((amount as i32) + 1, 6);
                    }
                    if let Some(ord) = rel.ordinary {
                        write_cells(
                            buildings[ord as usize].cells,
                            compact_cells,
                            cells,
                            &mut n_cell,
                        );
                    }
                }
            }
            match *target {
                ProjectTarget::Card(c) => push_card(c, &mut n_cards, cards),
                ProjectTarget::Folder(f) => {
                    push_folder_card(f, &mut n_cards, cards);
                    push_num(f as i32, &mut n_numbers, numbers);
                }
            }
            push_num(*pos as i32, &mut n_numbers, numbers);
            push_num(*token as i32, &mut n_numbers, numbers);
            for p in payments {
                match *p {
                    ProjectPayment::BreedingToken(c) => {
                        push_card(c, &mut n_cards, cards);
                        push_word(V::WORD_TOKEN, &mut n_args, words);
                    }
                    ProjectPayment::TrackTile => {
                        push_word(
                            V::word_id("base_project_requirement_icon_1"),
                            &mut n_args,
                            words,
                        );
                    }
                }
            }
            if let Some(rel) = release {
                push_card(rel.animal, &mut n_cards, cards);
                // Because `key = key[:5]` when is_rel_verb and release is Some, stop here!
                return;
            }
            if *extra_workers > 0 {
                push_word(V::word_id("extra_workers"), &mut n_args, words);
                push_num(*extra_workers as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::ProjectOrderProject => words[0] = V::word_id("project"),
        ActionKey::ProjectOrderCube => words[0] = V::word_id("cube"),
        ActionKey::ProjectOrderIdx(idx) => {
            words[0] = V::word_id("project");
            push_num(*idx as i32, &mut n_numbers, numbers);
        }
        ActionKey::BreakToken { item, idx } => {
            words[0] = V::WORD_TOKEN;
            push_word(V::word_id(item.kind_str()), &mut n_args, words);
            match *item {
                BreakIncomeItem::Appeal => push_word(V::word_id("track"), &mut n_args, words),
                BreakIncomeItem::Kiosk | BreakIncomeItem::Map => {
                    push_word(V::word_id("income"), &mut n_args, words)
                }
                BreakIncomeItem::Region(rid) => {
                    push_word(V::word_id(rid.as_str()), &mut n_args, words)
                }
                BreakIncomeItem::Token(i) | BreakIncomeItem::TokenOnce(i) => {
                    let w = match i {
                        0 => V::word_id("0"),
                        1 => V::word_id("1"),
                        2 => V::word_id("2"),
                        3 => V::word_id("3"),
                        4 => V::word_id("4"),
                        5 => V::word_id("5"),
                        _ => V::WORD_UNKNOWN,
                    };
                    push_word(w, &mut n_args, words);
                }
                BreakIncomeItem::Sponsor(cid) => push_card(cid, &mut n_cards, cards),
            }
            push_num(*idx as i32, &mut n_numbers, numbers);
        }
        ActionKey::DiscardDisplay(i) => {
            words[0] = V::word_id("discard_display");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::DiscardHand(c) => {
            words[0] = V::word_id("discard_hand");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::ReturnWorker(t) => {
            words[0] = V::word_id("return_worker");
            push_word(V::word_id(t.as_str()), &mut n_args, words);
        }
        ActionKey::Search(ic) => {
            words[0] = V::word_id("search");
            push_word(V::word_id(ic.as_str()), &mut n_args, words);
        }
        ActionKey::Adapt(cs) => {
            words[0] = V::word_id("adapt");
            for &c in cs {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::Reef { source, idx } => {
            words[0] = V::word_id("reef");
            if let Some(c) = *source {
                push_card(c, &mut n_cards, cards);
            }
            push_num(*idx as i32, &mut n_numbers, numbers);
        }
        ActionKey::Sell(c) => {
            words[0] = V::word_id("sell");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::Harbor(c) => {
            words[0] = V::word_id("harbor");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::Mark(i) => {
            words[0] = V::word_id("mark");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::CopyUncoveredBonus(cell) => {
            words[0] = V::word_id("copy_uncovered_bonus");
            write_cells(cell.bit(), compact_cells, cells, &mut n_cell);
        }
        ActionKey::AnimalPlay {
            verb,
            target,
            housing,
            modifiers,
        } => {
            let vstr = verb.as_str();
            words[0] = animal_play_verb_word_id(*verb);
            if modifiers.ignore_req_tile {
                numbers[V::OPTION_NUMBERS - 2] = 1.0;
            }
            if let AnimalHousing::Aquarium(ref alloc) = *housing {
                for &(bid, amount) in alloc {
                    let tidx = tank_alloc_idx(buildings[bid as usize].kind);
                    numbers[1 + tidx] = div_f32((amount as i32) + 1, 6);
                }
            }
            match *target {
                ProjectTarget::Card(c) => push_card(c, &mut n_cards, cards),
                ProjectTarget::Folder(f) => {
                    push_folder_card(f, &mut n_cards, cards);
                    push_num(f as i32, &mut n_numbers, numbers);
                }
            }
            if let AnimalHousing::Building(bid) = *housing {
                // offset == 2, fkind == "act_animals", verb in ("play", "play_display")
                if matches!(frame, Frame::ActAnimals { .. })
                    && matches!(vstr, "play" | "play_display")
                {
                    write_cells(
                        buildings[bid as usize].cells,
                        compact_cells,
                        cells,
                        &mut n_cell,
                    );
                }
                push_num(bid as i32, &mut n_numbers, numbers);
            }
            if let Some((src, req)) = modifiers.camouflage {
                push_card(src, &mut n_cards, cards);
                push_word(V::word_id(req.as_str()), &mut n_args, words);
            }
            if let Some(req) = modifiers.waiver {
                push_word(V::word_id("variant_waiver"), &mut n_args, words);
                push_word(V::word_id(req.as_str()), &mut n_args, words);
            }
            if modifiers.ignore_req_tile {
                push_word(
                    V::word_id("ignore_animal_requirements_3"),
                    &mut n_args,
                    words,
                );
            }
            if modifiers.extra_payment {
                push_word(V::word_id("extra_payment"), &mut n_args, words);
            }
        }
        ActionKey::TakeSmall(i) => {
            words[0] = V::word_id("take_small");
            push_folder_card(*i, &mut n_cards, cards);
            push_num(*i as i32, &mut n_numbers, numbers);
        }
        ActionKey::MigrateAquarium {
            animal,
            source,
            target,
            ordinary,
        } => {
            words[0] = V::word_id("migrate_aquarium");
            // allocations = (key[3]=target, key[2]=source)
            for &(bid, amount) in target {
                let tidx = tank_alloc_idx(buildings[bid as usize].kind);
                numbers[1 + tidx] = div_f32((amount as i32) + 1, 6);
            }
            for &(bid, amount) in source {
                let tidx = tank_alloc_idx(buildings[bid as usize].kind);
                numbers[7 + tidx] = div_f32((amount as i32) + 1, 6);
            }
            if let Some(ord) = *ordinary {
                write_cells(
                    buildings[ord as usize].cells,
                    compact_cells,
                    cells,
                    &mut n_cell,
                );
            }
            push_card(*animal, &mut n_cards, cards);
        }
        ActionKey::Reveal => words[0] = V::word_id("reveal"),
        ActionKey::XForMoney => words[0] = V::word_id("x_for_money"),
        ActionKey::MoneyForX => words[0] = V::word_id("money_for_x"),
        ActionKey::SharkAttack(cs) => {
            words[0] = V::word_id("shark_attack");
            for &c in cs {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::Sawing(mask) => {
            words[0] = V::word_id("sawing");
            write_cells(*mask, compact_cells, cells, &mut n_cell);
        }
        ActionKey::Glide(cs) => {
            words[0] = V::word_id("glide");
            for &c in cs {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::Tuck(cs) => {
            words[0] = V::word_id("tuck");
            for &c in cs {
                push_card(c, &mut n_cards, cards);
            }
        }
        ActionKey::Reputation => words[0] = V::word_id("reputation"),
        ActionKey::Kiosk => words[0] = V::word_id("kiosk"),
        ActionKey::Copy(cid, idx) => {
            words[0] = V::word_id("copy");
            push_card(*cid, &mut n_cards, cards);
            push_num(*idx as i32, &mut n_numbers, numbers);
        }
        ActionKey::Pick(cid) => {
            words[0] = V::word_id("pick");
            push_card(*cid, &mut n_cards, cards);
        }
        ActionKey::Boost(slot) => {
            words[0] = V::word_id("boost");
            push_num(*slot as i32, &mut n_numbers, numbers);
        }
        ActionKey::Target(q) => {
            words[0] = V::word_id("target");
            // RT-66: preserve v18 native prefix bit-identity across enc_v20=false/true (C signed `%`
            // matching `_encode_cy.pyx:202`) so graft_v20 achieves exact 0.00e+00 Step-0 equivalence
            // and frozen v18 opponents / anchor_net inside PpoVecEnv experience zero OOD.
            let _ = enc_v20;
            let rel = ((fplayer as i32) - (*q as i32)) % (N_PLAYERS as i32);
            push_num(rel, &mut n_numbers, numbers);
        }
        ActionKey::Card => words[0] = V::word_id("card"),
        ActionKey::Break => words[0] = V::word_id("break"),
        ActionKey::SponsorPlay { card, discount } => {
            words[0] = V::word_id("play");
            push_card(*card, &mut n_cards, cards);
            if *discount {
                push_word(V::word_id("sponsor_discount"), &mut n_args, words);
            }
        }
        ActionKey::SponsorPlayDisplay { folder, discount } => {
            words[0] = V::word_id("play_display");
            push_folder_card(*folder, &mut n_cards, cards);
            push_num(*folder as i32, &mut n_numbers, numbers);
            if *discount {
                push_word(V::word_id("sponsor_discount"), &mut n_args, words);
            }
        }
        ActionKey::SponsorMoneyMode => words[0] = V::word_id("sponsor_money_mode"),
        ActionKey::SponsorPlayMode => words[0] = V::word_id("sponsor_play_mode"),
        ActionKey::XForReputation => words[0] = V::word_id("x_for_reputation"),
        ActionKey::MoneyForReputation => words[0] = V::word_id("money_for_reputation"),
        ActionKey::SponsorDiscardMoney(c) => {
            words[0] = V::word_id("sponsor_discard_money");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::SponsorDiscardCoupon(c) => {
            words[0] = V::word_id("sponsor_discard_coupon");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::SponsorDiscardPlay(d, c) => {
            words[0] = V::word_id("sponsor_discard_play");
            push_card(*d, &mut n_cards, cards);
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::SponsorDiscardSnap(d, folder) => {
            words[0] = V::word_id("sponsor_discard_snap");
            push_card(*d, &mut n_cards, cards);
            if let Some(f) = *folder {
                push_folder_card(f, &mut n_cards, cards);
                push_num(f as i32, &mut n_numbers, numbers);
            }
        }
        ActionKey::PlaceSponsor(mask) => {
            words[0] = V::word_id("place");
            write_cells(*mask, compact_cells, cells, &mut n_cell);
        }
        ActionKey::WazaKindChoice(w) => {
            words[0] = V::word_id("kind");
            push_word(V::word_id(w.as_str()), &mut n_args, words);
        }
        ActionKey::Dive => words[0] = V::word_id("dive"),
        ActionKey::DiscardPerson(c) => {
            words[0] = V::word_id("discard_person");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::ExpandEnclosure(bid, cell) => {
            words[0] = V::word_id("expand_enclosure");
            push_num(*bid as i32, &mut n_numbers, numbers);
            write_cells(cell.bit(), compact_cells, cells, &mut n_cell);
        }
        ActionKey::Lift(mask) => {
            words[0] = V::word_id("lift");
            write_cells(*mask, compact_cells, cells, &mut n_cell);
        }
        ActionKey::RelocateSelected => words[0] = V::word_id("relocate_selected"),
        ActionKey::CancelRelocation => words[0] = V::word_id("cancel_relocation"),
        ActionKey::RelocateBuilding(bid, mask) => {
            words[0] = V::word_id("relocate_building");
            push_num(*bid as i32, &mut n_numbers, numbers);
            write_cells(*mask, compact_cells, cells, &mut n_cell);
        }
        ActionKey::TuckOne(c) => {
            words[0] = V::word_id("tuck");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::StoreCard(c) => {
            words[0] = V::word_id("store_card");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::ReturnStored(c) => {
            words[0] = V::word_id("return_stored");
            push_card(*c, &mut n_cards, cards);
        }
        ActionKey::ClaimContinent(cont, rew) => {
            words[0] = V::word_id("claim_continent");
            push_word(continent_word_id(*cont), &mut n_args, words);
            push_word(V::word_id(rew.as_str()), &mut n_args, words);
        }
        ActionKey::Rescue(c) => {
            words[0] = V::word_id("rescue");
            push_card(*c, &mut n_cards, cards);
        }
    }
}

/// Write additive v20 option-numbers extensions (`n_full[15..34]`, len = 19) for non-build options
/// (`[27..33]` = 6 Marine Worlds animal universities one-hot, `[33]` = `ProjectSupport extra_workers / 3.0`).
/// Note: full `encode_batch_v20` / `write_build_option_v20` ALSO populates `[15..27]` build hex geometry!
pub fn write_option_v20_extensions(opt: &ActionKey, out: &mut [f32]) {
    debug_assert_eq!(out.len(), V::OPT_NUMBERS_V20 - V::OPTION_NUMBERS);
    out.fill(0.0);
    match *opt {
        ActionKey::University { uni, .. } if uni.is_animal() => {
            let aidx = (uni as usize).saturating_sub(3);
            if aidx < 6 {
                out[12 + aidx] = 1.0;
            }
        }
        ActionKey::ProjectSupport { extra_workers, .. } => {
            out[18] = (extra_workers as f32) / 3.0;
        }
        _ => {}
    }
}

/// Encode a single option row with optional `enc_v20` (`OPT_NUMBERS_V20 = 34`) additive extensions.
#[allow(clippy::too_many_arguments)]
pub fn encode_option_row_v20(
    state: &GameState,
    frame: &Frame,
    opt: &ActionKey,
    compact_cells: bool,
    enc_v20: bool,
    words: &mut [i16],
    cards: &mut [i16],
    numbers: &mut [f32],
    cells: &mut [u8],
) {
    let expected = if enc_v20 {
        V::OPT_NUMBERS_V20
    } else {
        V::OPTION_NUMBERS
    };
    debug_assert!(
        numbers.len() >= expected,
        "numbers len {} < expected {expected}",
        numbers.len()
    );
    encode_option_row(
        state,
        frame,
        opt,
        compact_cells,
        enc_v20,
        words,
        cards,
        &mut numbers[..V::OPTION_NUMBERS],
        cells,
    );
    if enc_v20 {
        write_option_v20_extensions(opt, &mut numbers[V::OPTION_NUMBERS..V::OPT_NUMBERS_V20]);
    }
}

/// Encode a single decision directly into pre-zeroed output slices, returning the number of non-zero
/// card-set slots (used to compute batch `pack_len`).
#[allow(clippy::too_many_arguments)]
pub fn encode_one_into(
    state: &GameState,
    options: &[ActionKey],
    cfg: EncodeConfig,
    data: &GameData,
    scalars_out: &mut [f32],
    context_out: &mut [i16],
    sets_out: &mut [i16],
    set_extras_out: &mut [f32],
    maps_dyn_out: &mut [u8],
    maps_bid_out: &mut [i16],
    priv_sets_out: &mut [i16],
    priv_pos_out: &mut [f32],
    priv_scalars_out: &mut [f32],
    opt_words_out: &mut [i16],
    opt_cards_out: &mut [i16],
    opt_numbers_out: &mut [f32],
    opt_cells_out: &mut [u8],
    opt_slots_out: &mut [i16],
) -> usize {
    encode_one_into_v20(
        state,
        options,
        cfg,
        false,
        data,
        scalars_out,
        context_out,
        sets_out,
        set_extras_out,
        maps_dyn_out,
        maps_bid_out,
        priv_sets_out,
        priv_pos_out,
        priv_scalars_out,
        opt_words_out,
        opt_cards_out,
        opt_numbers_out,
        opt_cells_out,
        opt_slots_out,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_one_into_v20(
    state: &GameState,
    options: &[ActionKey],
    cfg: EncodeConfig,
    enc_v20: bool,
    data: &GameData,
    scalars_out: &mut [f32],
    context_out: &mut [i16],
    sets_out: &mut [i16],
    set_extras_out: &mut [f32],
    maps_dyn_out: &mut [u8],
    maps_bid_out: &mut [i16],
    priv_sets_out: &mut [i16],
    priv_pos_out: &mut [f32],
    priv_scalars_out: &mut [f32],
    opt_words_out: &mut [i16],
    opt_cards_out: &mut [i16],
    opt_numbers_out: &mut [f32],
    opt_cells_out: &mut [u8],
    opt_slots_out: &mut [i16],
    v20_global_out: Option<&mut [f32]>,
) -> usize {
    let frame = state.stack.last().expect("empty stack in encode_one_into");
    let me_idx = frame.player() as usize;
    let opp_idx = 1 - me_idx;
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];
    let me_icons = me.icons(data);
    let opp_icons = opp.icons(data);
    let max_seats = cfg.max_seats;

    // 1. Scalars
    write_player_scalars(me, &me_icons, data, &mut scalars_out[0..V::PLAYER_SCALAR_WIDTH]);
    write_player_scalars(
        opp,
        &opp_icons,
        data,
        &mut scalars_out[V::PLAYER_SCALAR_WIDTH..2 * V::PLAYER_SCALAR_WIDTH],
    );
    let mut g = max_seats * V::PLAYER_SCALAR_WIDTH;
    // active seats mask
    scalars_out[g] = 1.0;
    scalars_out[g + 1] = 1.0;
    g += max_seats;

    // global 5
    scalars_out[g] = div_f32(state.break_pos, T::BREAK_TRACK_2P);
    scalars_out[g + 1] = div_usize_f32(state.donations, 5);
    scalars_out[g + 2] = div_usize_f32(state.deck.len(), 200);
    scalars_out[g + 3] = f32::from(state.final_turns.is_some());
    scalars_out[g + 4] = div_usize_f32(state.stack.len(), 4);
    g += 5;

    // end_by per seat
    scalars_out[g] = f32::from(state.end_by == Some(me_idx as u8));
    scalars_out[g + 1] = f32::from(state.end_by == Some(opp_idx as u8));
    g += max_seats;

    // partner zoos available (5)
    for cont in Continent::ALL {
        scalars_out[g] = f32::from((state.partner_zoos_available & cont.bit()) != 0);
        g += 1;
    }
    // base universities available (3)
    for uni in University::BASE {
        scalars_out[g] = f32::from((state.universities_available & uni.bit()) != 0);
        g += 1;
    }
    // animal universities available for `me` (6)
    for uni in University::ANIMAL {
        scalars_out[g] = f32::from(E::can_take_university(state, me_idx as u8, uni, false));
        g += 1;
    }
    // bonus tiles at spaces 5, 8, 15 (3 * 15 = 45)
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_5.contains(&tile));
        g += 1;
    }
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_8.contains(&tile));
        g += 1;
    }
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_15.contains(&tile));
        g += 1;
    }

    // frame numbers (14) & frame flags (13)
    let (fnums, rest) = scalars_out[g..g + 27].split_at_mut(14);
    write_frame_scalars(frame, fnums, rest);
    g += 27;

    // map one-hot per seat (max_seats * 25; exact index in MARINE_MAP_NAMES)
    debug_assert_eq!(g, cfg.map_onehot_scalar_offset());
    scalars_out[g + me.zoo.map_id.oracle_onehot_idx()] = 1.0;
    scalars_out[g + 25 + opp.zoo.map_id.oracle_onehot_idx()] = 1.0;
    g += max_seats * 25;

    // opponent last_action one-hot ((max_seats - 1) * 6)
    if let Some(la) = opp.last_action {
        let la_idx = match la {
            LastAction::Action(a) => a.idx(),
            LastAction::XToken => 5,
        };
        scalars_out[g + la_idx] = 1.0;
    }
    g += (max_seats - 1) * 6;

    // discard pile summary (20 sums / 20.0 + len / 50.0)
    if !state.discard.is_empty() {
        let mut sum = [0u32; 20];
        for &cid in &state.discard {
            let row = &V::CARD_SUMMARY[cid.index()];
            for k in 0..20 {
                sum[k] += row[k] as u32;
            }
        }
        for k in 0..20 {
            scalars_out[g + k] = (sum[k] as f32) / 20.0;
        }
        scalars_out[g + 20] = div_usize_f32(state.discard.len(), 50);
    }
    g += V::PRIV_SCALARS;

    // action_draft private view (1 + max_seats + 60)
    if let Some(ref ad) = state.action_draft {
        scalars_out[g] = div_f32(ad.round as i32, 3);
        scalars_out[g + 1] = f32::from(ad.submitted[me_idx]);
        scalars_out[g + 2] = f32::from(ad.submitted[opp_idx]);
        let base_v = g + 1 + max_seats;
        for (vi, &var) in ActionCardVariant::ALL_20.iter().enumerate() {
            scalars_out[base_v + vi] = f32::from(ad.packets[me_idx].contains(&var));
            scalars_out[base_v + 20 + vi] = f32::from(ad.kept[me_idx].contains(&var));
            scalars_out[base_v + 40 + vi] = f32::from(ad.required[me_idx] == Some(var));
        }
    }
    g += 1 + max_seats + 60;

    // action variants per seat (max_seats * 25)
    for (s_i, pl) in [me, opp].into_iter().enumerate() {
        let base = g + s_i * 25;
        for a in ActionKind::ALL {
            let v = pl.action_variants[a.idx()] as usize;
            if v < 5 {
                scalars_out[base + a.idx() * 5 + v] = 1.0;
            }
        }
    }
    g += max_seats * 25;

    // ruleset & discard_boost flags (4 + max_seats)
    scalars_out[g] = 1.0; // marine
    scalars_out[g + 1] = 1.0; // draft_enabled
    scalars_out[g + 2] = 0.0; // peaceful
    scalars_out[g + 3] = f32::from(state.turn_flags.discard_boost);
    scalars_out[g + 4] = f32::from(me.discard_boost_unlocked);
    scalars_out[g + 5] = f32::from(opp.discard_boost_unlocked);
    g += 4 + max_seats;
    debug_assert_eq!(g, cfg.total_scalars());

    // 2. Context words (`WORD_INDEX.get(frame.kind, UNKNOWN)`, `WORD_INDEX.get(parent, NONE)`)
    let parent_w = if state.stack.len() > 1 {
        let w = V::word_id(state.stack[state.stack.len() - 2].kind_str());
        if w == V::WORD_UNKNOWN {
            V::WORD_NONE
        } else {
            w
        }
    } else {
        V::WORD_NONE
    };
    context_out[0] = V::word_id(frame.kind_str());
    context_out[1] = parent_w;

    // 3. Sets + set_extras
    let use_v18 = cfg.v18_housing || enc_v20;
    let se = cfg.set_extra_stride_v20(enc_v20);
    let display_hidden = matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. });

    // 3a. Hand
    let anim_up = me.is_upgraded(ActionKind::Animals);
    let spon_power = if !me.slots.is_empty() {
        me.action_power(ActionKind::Sponsors, data)
            + me.xtokens
            + i32::from(me.is_upgraded(ActionKind::Sponsors))
    } else {
        0
    };
    for (i, &cid) in me.hand.iter().take(24).enumerate() {
        let at = SLICE_HAND + i;
        sets_out[at] = cid.0 as i16;
        let card = data.card(cid);
        let (meets, affordable) = match card.card_type {
            CardType::Animal => (
                meets_marine_animal_reqs(me, cid, &me_icons, anim_up, data),
                card.cost <= me.money,
            ),
            CardType::Sponsor => (
                sponsors::meets_requirements(state, me_idx as u8, card, data),
                !me.slots.is_empty() && card.level <= spon_power,
            ),
            _ => (false, false),
        };
        set_extras_out[at * se] = f32::from(meets);
        set_extras_out[at * se + 1] = f32::from(affordable);
    }

    // 3b. Zoo (me & opp)
    for (base, pl) in [(SLICE_ZOO, me), (SLICE_OTHER_ZOO, opp)] {
        for (i, &cid) in pl.zoo_cards.iter().take(48).enumerate() {
            let at = base + i;
            sets_out[at] = cid.0 as i16;
            let tok_val = match pl.card_tokens.iter().find(|&&(k, _)| k == cid) {
                Some(&(_, CardTokenVal::Int(n))) => n,
                Some(&(_, CardTokenVal::Waza(_))) => 1,
                None => 0,
            };
            set_extras_out[at * se] = div_f32(tok_val, 5);
            set_extras_out[at * se + 1] = f32::from(pl.is_rescued(cid));
            if use_v18 {
                if let Some(&(_, bid, _)) = pl.housing.iter().find(|&&(c, _, _)| c == cid) {
                    if let Some(b) = pl.zoo.buildings.get(bid as usize) {
                        set_extras_out[at * se + 4] = (b.size as f32) / 5.0;
                        set_extras_out[at * se + 6] = f32::from(matches!(
                            b.kind,
                            BuildingKind::PettingZoo
                                | BuildingKind::ReptileHouse
                                | BuildingKind::Aviary
                        ));
                        set_extras_out[at * se + 7] = (pl.zoo.adjacent_terrain(
                            &data.map(pl.zoo.map_id).bits,
                            b.cells,
                            Terrain::Rock,
                        ) as f32)
                            / 3.0;
                        set_extras_out[at * se + 8] = (pl.zoo.adjacent_terrain(
                            &data.map(pl.zoo.map_id).bits,
                            b.cells,
                            Terrain::Water,
                        ) as f32)
                            / 3.0;
                    }
                } else if pl.aquarium_animals.contains(&cid) {
                    set_extras_out[at * se + 4] = 0.6;
                    set_extras_out[at * se + 5] = 1.0;
                }
            }
        }
    }

    // 3c. Display (compacted non-None to front; zeroed if display_hidden)
    if !display_hidden {
        let reachable = T::reputation_folders(me.reputation);
        let mut at = SLICE_DISPLAY;
        for (folder, slot) in state.display.iter().enumerate() {
            if let Some(cid) = *slot {
                sets_out[at] = cid.0 as i16;
                set_extras_out[at * se] = div_usize_f32(folder + 1, 6);
                set_extras_out[at * se + 1] = f32::from(folder < reachable);
                if let Some(owner) = state.display_mark_of(cid) {
                    set_extras_out[at * se + 2] = f32::from(owner as usize == me_idx);
                    // RT-66: preserve v18 native prefix bit-identity across enc_v20=false/true.
                    let rel = ((me_idx as i32) - (owner as i32)) % (N_PLAYERS as i32);
                    set_extras_out[at * se + 3] = rel as f32;
                }
                at += 1;
            }
        }
    }

    // 3d. Projects (base_projects + projects, max 12)
    for (pat, &cid) in (SLICE_PROJECTS..).zip(
        state
            .base_projects
            .iter()
            .chain(state.projects.iter())
            .take(12),
    ) {
        sets_out[pat] = cid.0 as i16;
        let total_slots = data.card(cid).project.as_ref().map_or(0, |p| p.slots.len());
        let slots = state.project_tokens_of(cid);
        let (mut n_me, mut n_opp, mut n_blk, mut n_taken) = (0usize, 0usize, 0usize, 0usize);
        for s in slots.into_iter().flatten() {
            n_taken += 1;
            match s {
                ProjectSlotOwner::Player(p) if p as usize == me_idx => n_me += 1,
                ProjectSlotOwner::Player(_) => n_opp += 1,
                ProjectSlotOwner::Blocked => n_blk += 1,
            }
        }
        set_extras_out[pat * se] = n_me as f32;
        set_extras_out[pat * se + 1] = n_opp as f32;
        set_extras_out[pat * se + 2] = n_blk as f32;
        set_extras_out[pat * se + 3] = total_slots.saturating_sub(n_taken) as f32;
        if enc_v20 {
            write_project_v20_tiers(
                state,
                cid,
                me_idx,
                data,
                &mut set_extras_out[pat * se + V::SET_EXTRA_V18..pat * se + V::SET_EXTRA_V20],
            );
        }
    }

    // 3e. Final scoring cards (me, max 5)
    for (i, &cid) in me.final_cards.iter().take(5).enumerate() {
        let at = SLICE_FINAL + i;
        sets_out[at] = cid.0 as i16;
        let (cur_cons, val_opt) = scoring::final_conservation_and_value(state, me_idx, cid, data);
        let progress = match data.card(cid).endgame.as_ref().map(|e| &e.scoring) {
            Some(EndgameScoringSpec::Threshold(thresholds)) if val_opt.is_some() => {
                let max_t = thresholds.iter().map(|&(m, _)| m).max().unwrap_or(1).max(1);
                ((val_opt.unwrap() as f64) / (max_t as f64)).clamp(0.0, 1.0) as f32
            }
            _ => ((cur_cons as f64) / 4.0).clamp(0.0, 1.0) as f32,
        };
        set_extras_out[at * se] = div_f32(cur_cons, 4);
        set_extras_out[at * se + 1] = progress;
    }

    // 3f. Other known hand (max 24)
    if !opp.public_hand.is_empty() {
        let mut seen = [false; V::N_CARDS];
        for &c in &opp.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &me.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &state.discard {
            seen[c.index()] = true;
        }
        for &c in &me.hand {
            seen[c.index()] = true;
        }
        for &c in &me.final_cards {
            seen[c.index()] = true;
        }
        for c in state.display.iter().flatten() {
            seen[c.index()] = true;
        }
        for &c in &state.base_projects {
            seen[c.index()] = true;
        }
        for &c in &state.projects {
            seen[c.index()] = true;
        }
        let mut kat = SLICE_OTHER_KNOWN;
        let kstop = SLICE_OTHER_KNOWN + 24;
        for &c in &opp.public_hand {
            if !seen[c.index()] && kat < kstop {
                sets_out[kat] = c.0 as i16;
                kat += 1;
            }
        }
    }

    // 3g. Stored cards (me, max 3; Plan 11 Caves)
    for (i, &cid) in me.stored_cards.iter().take(3).enumerate() {
        sets_out[SLICE_STORED + i] = cid.0 as i16;
    }

    // Build reverse slot_of table (first slot + 1 for each card id in sets) & count present tokens
    let mut slot_of = [0i16; V::N_CARDS];
    let mut present_cnt = 0usize;
    for (idx, &cid) in sets_out.iter().enumerate().rev() {
        if cid > 0 {
            slot_of[cid as usize] = (idx + 1) as i16;
            present_cnt += 1;
        }
    }

    // 4. Compact maps
    let cell_f = cfg.cell_feature_stride_v20(enc_v20);
    let cell_stride = V::N_CELLS * cell_f;
    write_map_dyn(me, data, cell_f, &mut maps_dyn_out[0..cell_stride]);
    write_map_dyn(
        opp,
        data,
        cell_f,
        &mut maps_dyn_out[cell_stride..2 * cell_stride],
    );
    maps_bid_out[0] = me.zoo.map_id.oracle_board_id();
    maps_bid_out[1] = opp.zoo.map_id.oracle_board_id();

    // 5. Privileged features (zero when !cfg.privileged)
    if cfg.privileged {
        for (i, &cid) in opp.hand.iter().take(24).enumerate() {
            priv_sets_out[PRIV_OTHER_HAND + i] = cid.0 as i16;
        }
        for (i, &cid) in opp.final_cards.iter().take(2).enumerate() {
            priv_sets_out[PRIV_OTHER_FINAL + i] = cid.0 as i16;
        }
        let dk_len = state.deck.len();
        let n_next = dk_len.min(12);
        for i in 0..n_next {
            let cid = state.deck[dk_len - 1 - i];
            priv_sets_out[PRIV_DECK_NEXT + i] = cid.0 as i16;
            priv_pos_out[PRIV_DECK_NEXT + i] = ((i + 1) as f32) / (n_next as f32);
        }
        if dk_len > 12 {
            let mut sum = [0u32; 20];
            for &cid in &state.deck[..dk_len - 12] {
                let row = &V::CARD_SUMMARY[cid.index()];
                for k in 0..20 {
                    sum[k] += row[k] as u32;
                }
            }
            for k in 0..20 {
                priv_scalars_out[k] = (sum[k] as f32) / 50.0;
            }
        }
        priv_scalars_out[20] = div_usize_f32(dk_len, 200);
    }

    // 6. Option rows + option_slots (supports v17/v18 stride=15 and v20 stride=34)
    let cell_row_len = cfg.option_cell_stride();
    let opt_enc_v20 = enc_v20
        || (!options.is_empty() && opt_numbers_out.len() == options.len() * V::OPT_NUMBERS_V20);
    let opt_num_stride = cfg.option_numbers_stride_v20(opt_enc_v20);
    for (i, opt) in options.iter().enumerate() {
        let w_sl = &mut opt_words_out[i * 3..(i + 1) * 3];
        let c_sl = &mut opt_cards_out[i * 5..(i + 1) * 5];
        let n_full = &mut opt_numbers_out[i * opt_num_stride..(i + 1) * opt_num_stride];
        let cl_sl = &mut opt_cells_out[i * cell_row_len..(i + 1) * cell_row_len];
        encode_option_row(
            state,
            frame,
            opt,
            cfg.compact_option_cells,
            opt_enc_v20,
            w_sl,
            c_sl,
            &mut n_full[..V::OPTION_NUMBERS],
            cl_sl,
        );
        if opt_enc_v20 {
            write_build_option_v20(
                state,
                frame,
                opt,
                data,
                &mut n_full[V::OPTION_NUMBERS..V::OPT_NUMBERS_V20],
            );
        }
        let s_sl = &mut opt_slots_out[i * 5..(i + 1) * 5];
        for j in 0..5 {
            s_sl[j] = slot_of[c_sl[j] as usize];
        }
    }

    if let Some(vg) = v20_global_out {
        encode_v20_global(state, data, vg);
    }

    present_cnt
}

/// Encode a batch of `(state, options)` pairs directly into flat contiguous buffers.
/// Uses `rayon` parallel encoding automatically for batches with `>= 32` states!
pub fn encode_batch(
    items: &[(&GameState, &[ActionKey])],
    cfg: EncodeConfig,
    data: &GameData,
) -> EncodedBatch {
    encode_batch_v20(items, cfg, false, data).base
}

/// Encode a batch of `(state, options)` pairs with opt-in `v20` additive suffix extensions.
/// When `enc_v20 == false`, output is 100% bit-identical to `encode_batch` and `v20_global` is empty.
pub fn encode_batch_v20(
    items: &[(&GameState, &[ActionKey])],
    mut cfg: EncodeConfig,
    enc_v20: bool,
    data: &GameData,
) -> EncodedBatchV20 {
    if enc_v20 {
        cfg.v18_housing = true;
    }
    let b = items.len();
    let n_scalars = cfg.total_scalars();
    let n_sets = cfg.n_set_slots();
    let se_stride = cfg.set_extra_stride_v20(enc_v20);
    let map_dyn_len = cfg.max_seats * V::N_CELLS * cfg.cell_feature_stride_v20(enc_v20);
    let cell_stride = cfg.option_cell_stride();
    let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);

    let mut counts = Vec::with_capacity(b);
    let mut offsets = Vec::with_capacity(b);
    let mut total_options = 0usize;
    for &(_, opts) in items {
        offsets.push(total_options);
        counts.push(opts.len() as i32);
        total_options += opts.len();
    }

    let mut owner = Vec::with_capacity(total_options);
    for (bi, &cnt) in counts.iter().enumerate() {
        for _ in 0..cnt {
            owner.push(bi as i64);
        }
    }

    let mut scalars = vec![0.0f32; b * n_scalars];
    let mut context = vec![0i16; b * 2];
    let mut sets = vec![0i16; b * n_sets];
    let mut set_extras = vec![0.0f32; b * n_sets * se_stride];
    let mut maps_dyn = vec![0u8; b * map_dyn_len];
    let mut maps_bid = vec![0i16; b * cfg.max_seats];
    let mut priv_sets = vec![0i16; b * V::PRIV_SLOTS];
    let mut priv_positions = vec![0.0f32; b * V::PRIV_SLOTS];
    let mut priv_scalars = vec![0.0f32; b * V::PRIV_SCALARS];
    let mut option_words = vec![0i16; total_options * 3];
    let mut option_cards = vec![0i16; total_options * 5];
    let mut option_numbers = vec![0.0f32; total_options * opt_num_stride];
    let mut option_cells = vec![0u8; total_options * cell_stride];
    let mut option_slots = vec![0i16; total_options * 5];
    let mut v20_global = if enc_v20 {
        vec![0.0f32; b * V::V20_GLOBAL_DIM]
    } else {
        Vec::new()
    };

    let pack_len = if b < 32 {
        let mut max_p = 1usize;
        for (bi, &(st, opts)) in items.iter().enumerate() {
            let off = offsets[bi];
            let n = opts.len();
            let vg_opt = if enc_v20 {
                Some(&mut v20_global[bi * V::V20_GLOBAL_DIM..(bi + 1) * V::V20_GLOBAL_DIM])
            } else {
                None
            };
            let p = encode_one_into_v20(
                st,
                opts,
                cfg,
                enc_v20,
                data,
                &mut scalars[bi * n_scalars..(bi + 1) * n_scalars],
                &mut context[bi * 2..(bi + 1) * 2],
                &mut sets[bi * n_sets..(bi + 1) * n_sets],
                &mut set_extras[bi * n_sets * se_stride..(bi + 1) * n_sets * se_stride],
                &mut maps_dyn[bi * map_dyn_len..(bi + 1) * map_dyn_len],
                &mut maps_bid[bi * cfg.max_seats..(bi + 1) * cfg.max_seats],
                &mut priv_sets[bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS],
                &mut priv_positions[bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS],
                &mut priv_scalars[bi * V::PRIV_SCALARS..(bi + 1) * V::PRIV_SCALARS],
                &mut option_words[off * 3..(off + n) * 3],
                &mut option_cards[off * 5..(off + n) * 5],
                &mut option_numbers[off * opt_num_stride..(off + n) * opt_num_stride],
                &mut option_cells[off * cell_stride..(off + n) * cell_stride],
                &mut option_slots[off * 5..(off + n) * 5],
                vg_opt,
            );
            if p > max_p {
                max_p = p;
            }
        }
        max_p
    } else {
        // Safe disjoint parallel write via raw-pointer wrapper across disjoint item offsets!
        struct SendPtr<T>(*mut T);
        unsafe impl<T> Send for SendPtr<T> {}
        unsafe impl<T> Sync for SendPtr<T> {}

        let p_sc = SendPtr(scalars.as_mut_ptr());
        let p_cx = SendPtr(context.as_mut_ptr());
        let p_st = SendPtr(sets.as_mut_ptr());
        let p_se = SendPtr(set_extras.as_mut_ptr());
        let p_md = SendPtr(maps_dyn.as_mut_ptr());
        let p_mb = SendPtr(maps_bid.as_mut_ptr());
        let p_ps = SendPtr(priv_sets.as_mut_ptr());
        let p_pp = SendPtr(priv_positions.as_mut_ptr());
        let p_pc = SendPtr(priv_scalars.as_mut_ptr());
        let p_ow = SendPtr(option_words.as_mut_ptr());
        let p_oc = SendPtr(option_cards.as_mut_ptr());
        let p_on = SendPtr(option_numbers.as_mut_ptr());
        let p_ol = SendPtr(option_cells.as_mut_ptr());
        let p_os = SendPtr(option_slots.as_mut_ptr());
        let p_vg = SendPtr(if enc_v20 {
            v20_global.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        });

        (0..b)
            .into_par_iter()
            .map(|bi| {
                let (st, opts) = items[bi];
                let off = offsets[bi];
                let n = opts.len();
                // SAFETY: Every `bi` maps to strictly non-overlapping slices in each buffer.
                unsafe {
                    let _ = (
                        &p_sc, &p_cx, &p_st, &p_se, &p_md, &p_mb, &p_ps, &p_pp, &p_pc, &p_ow,
                        &p_oc, &p_on, &p_ol, &p_os, &p_vg,
                    );
                    let vg_opt = if enc_v20 {
                        Some(std::slice::from_raw_parts_mut(
                            p_vg.0.add(bi * V::V20_GLOBAL_DIM),
                            V::V20_GLOBAL_DIM,
                        ))
                    } else {
                        None
                    };
                    encode_one_into_v20(
                        st,
                        opts,
                        cfg,
                        enc_v20,
                        data,
                        std::slice::from_raw_parts_mut(p_sc.0.add(bi * n_scalars), n_scalars),
                        std::slice::from_raw_parts_mut(p_cx.0.add(bi * 2), 2),
                        std::slice::from_raw_parts_mut(p_st.0.add(bi * n_sets), n_sets),
                        std::slice::from_raw_parts_mut(
                            p_se.0.add(bi * n_sets * se_stride),
                            n_sets * se_stride,
                        ),
                        std::slice::from_raw_parts_mut(p_md.0.add(bi * map_dyn_len), map_dyn_len),
                        std::slice::from_raw_parts_mut(
                            p_mb.0.add(bi * cfg.max_seats),
                            cfg.max_seats,
                        ),
                        std::slice::from_raw_parts_mut(
                            p_ps.0.add(bi * V::PRIV_SLOTS),
                            V::PRIV_SLOTS,
                        ),
                        std::slice::from_raw_parts_mut(
                            p_pp.0.add(bi * V::PRIV_SLOTS),
                            V::PRIV_SLOTS,
                        ),
                        std::slice::from_raw_parts_mut(
                            p_pc.0.add(bi * V::PRIV_SCALARS),
                            V::PRIV_SCALARS,
                        ),
                        std::slice::from_raw_parts_mut(p_ow.0.add(off * 3), n * 3),
                        std::slice::from_raw_parts_mut(p_oc.0.add(off * 5), n * 5),
                        std::slice::from_raw_parts_mut(
                            p_on.0.add(off * opt_num_stride),
                            n * opt_num_stride,
                        ),
                        std::slice::from_raw_parts_mut(
                            p_ol.0.add(off * cell_stride),
                            n * cell_stride,
                        ),
                        std::slice::from_raw_parts_mut(p_os.0.add(off * 5), n * 5),
                        vg_opt,
                    )
                }
            })
            .reduce(|| 1usize, usize::max)
    };

    EncodedBatchV20 {
        base: EncodedBatch {
            batch_size: b,
            total_options,
            config: cfg,
            pack_len: pack_len.clamp(1, n_sets),
            scalars,
            context,
            sets,
            set_extras,
            maps_dyn,
            maps_bid,
            priv_sets,
            priv_positions,
            priv_scalars,
            option_words,
            option_cards,
            option_numbers,
            option_cells,
            option_slots,
            counts,
            owner,
        },
        enc_v20,
        v20_global,
    }
}
/// Compute exact count of non-zero card-set tokens in `0..170` for a 2p state, matching `encode_one_into`.
pub fn count_present_set_slots(state: &GameState) -> usize {
    let frame = state
        .stack
        .last()
        .expect("empty stack in count_present_set_slots");
    let me_idx = frame.player() as usize;
    let opp_idx = 1 - me_idx;
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];
    let display_hidden = matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. });

    let mut cnt = me.hand.len().min(24)
        + me.zoo_cards.len().min(48)
        + opp.zoo_cards.len().min(48)
        + (state.base_projects.len() + state.projects.len()).min(12)
        + me.final_cards.len().min(5)
        + me.stored_cards.len().min(3);

    if !display_hidden {
        for slot in &state.display {
            if slot.is_some() {
                cnt += 1;
            }
        }
    }

    if !opp.public_hand.is_empty() {
        let mut seen = [false; V::N_CARDS];
        for &c in &opp.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &me.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &state.discard {
            seen[c.index()] = true;
        }
        for &c in &me.hand {
            seen[c.index()] = true;
        }
        for &c in &me.final_cards {
            seen[c.index()] = true;
        }
        for c in state.display.iter().flatten() {
            seen[c.index()] = true;
        }
        for &c in &state.base_projects {
            seen[c.index()] = true;
        }
        for &c in &state.projects {
            seen[c.index()] = true;
        }
        let mut k = 0usize;
        for &c in &opp.public_hand {
            if !seen[c.index()] && k < 24 {
                k += 1;
            }
        }
        cnt += k;
    }

    cnt
}

#[inline]
fn write_zoo_card_extras_row(
    pl: &Player,
    cid: CardId,
    v18_housing: bool,
    data: &GameData,
    out: &mut [f32],
) {
    if !pl.card_tokens.is_empty() {
        let tok_val = match pl.card_tokens.iter().find(|&&(k, _)| k == cid) {
            Some(&(_, CardTokenVal::Int(n))) => n,
            Some(&(_, CardTokenVal::Waza(_))) => 1,
            None => 0,
        };
        out[0] = div_f32(tok_val, 5);
    }
    out[1] = f32::from(pl.is_rescued(cid));
    if v18_housing {
        if let Some(&(_, bid, _)) = pl.housing.iter().find(|&&(c, _, _)| c == cid) {
            if let Some(b) = pl.zoo.buildings.get(bid as usize) {
                out[4] = (b.size as f32) / 5.0;
                out[6] = f32::from(matches!(
                    b.kind,
                    BuildingKind::PettingZoo | BuildingKind::ReptileHouse | BuildingKind::Aviary
                ));
                out[7] =
                    (pl.zoo
                        .adjacent_terrain(&data.map(pl.zoo.map_id).bits, b.cells, Terrain::Rock)
                        as f32)
                        / 3.0;
                out[8] =
                    (pl.zoo
                        .adjacent_terrain(&data.map(pl.zoo.map_id).bits, b.cells, Terrain::Water)
                        as f32)
                        / 3.0;
            }
        } else if !pl.aquarium_animals.is_empty() && pl.aquarium_animals.contains(&cid) {
            out[4] = 0.6;
            out[5] = 1.0;
        }
    }
}

/// Caller-owned pre-allocated contiguous state buffers for zero-copy packed encoding.
pub struct PackedStateBuffers<'a> {
    pub scalars: &'a mut [f32],
    pub context: &'a mut [i16],
    pub packed_card_ids: &'a mut [i16],
    pub packed_set_extras: &'a mut [f32],
    pub packed_slot_kind: &'a mut [u8],
    pub maps_dyn: &'a mut [u8],
    pub maps_bid: &'a mut [i16],
    pub priv_sets: Option<&'a mut [i16]>,
    pub priv_positions: Option<&'a mut [f32]>,
    pub priv_scalars: Option<&'a mut [f32]>,
}

/// Caller-owned pre-allocated contiguous option buffers for zero-copy packed encoding.
pub struct PackedOptionBuffers<'a> {
    pub option_words: &'a mut [i16],
    pub option_cards: &'a mut [i16],
    pub option_numbers: &'a mut [f32],
    pub option_cell_ids: &'a mut [u8],
    pub option_packed_slots: &'a mut [i16],
    pub option_build_cat: &'a mut [u8],
    pub counts: &'a mut [i32],
    pub owner: &'a mut [i32],
}

#[derive(Copy, Clone, Debug)]
pub struct PackedEncodeResult {
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
}

/// Encode a single decision directly into dirty/reusable caller slices using pre-packed card slots
/// (`0..pack_len`), zeroing only its own cache-hot slices in-place!
/// When `options_and_bufs` is `None`, skips option encoding entirely (for value-only bootstrap).
/// Per-item option slice target for `encode_one_packed_into`.
pub struct PackedOneOptions<'a> {
    pub batch_idx: usize,
    pub options: &'a [ActionKey],
    pub words: &'a mut [i16],
    pub cards: &'a mut [i16],
    pub numbers: &'a mut [f32],
    pub cell_ids: &'a mut [u8],
    pub packed_slots: &'a mut [i16],
    pub build_cat: &'a mut [u8],
    pub owner: &'a mut [i32],
}

#[allow(clippy::too_many_arguments)]
pub fn encode_one_packed_into(
    state: &GameState,
    pack_len: usize,
    cfg: EncodeConfig,
    data: &GameData,
    scalars_out: &mut [f32],
    context_out: &mut [i16],
    packed_card_ids_out: &mut [i16],
    packed_set_extras_out: &mut [f32],
    packed_slot_kind_out: &mut [u8],
    maps_dyn_out: &mut [u8],
    maps_bid_out: &mut [i16],
    priv_out: Option<(&mut [i16], &mut [f32], &mut [f32])>,
    options_out: Option<PackedOneOptions<'_>>,
) -> usize {
    encode_one_packed_into_v20(
        state,
        pack_len,
        cfg,
        false,
        data,
        scalars_out,
        context_out,
        packed_card_ids_out,
        packed_set_extras_out,
        packed_slot_kind_out,
        maps_dyn_out,
        maps_bid_out,
        priv_out,
        options_out,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_one_packed_into_v20(
    state: &GameState,
    pack_len: usize,
    cfg: EncodeConfig,
    enc_v20: bool,
    data: &GameData,
    scalars_out: &mut [f32],
    context_out: &mut [i16],
    packed_card_ids_out: &mut [i16],
    packed_set_extras_out: &mut [f32],
    packed_slot_kind_out: &mut [u8],
    maps_dyn_out: &mut [u8],
    maps_bid_out: &mut [i16],
    priv_out: Option<(&mut [i16], &mut [f32], &mut [f32])>,
    options_out: Option<PackedOneOptions<'_>>,
    v20_global_out: Option<&mut [f32]>,
) -> usize {
    let frame = state
        .stack
        .last()
        .expect("empty stack in encode_one_packed_into");
    let me_idx = frame.player() as usize;
    let opp_idx = 1 - me_idx;
    let me = &state.players[me_idx];
    let opp = &state.players[opp_idx];
    let me_icons = me.icons(data);
    let opp_icons = opp.icons(data);
    let max_seats = cfg.max_seats;

    // 1. Scalars (zero local slice in L1/L2 cache before writing)
    scalars_out.fill(0.0);
    write_player_scalars(me, &me_icons, data, &mut scalars_out[0..V::PLAYER_SCALAR_WIDTH]);
    write_player_scalars(
        opp,
        &opp_icons,
        data,
        &mut scalars_out[V::PLAYER_SCALAR_WIDTH..2 * V::PLAYER_SCALAR_WIDTH],
    );
    let mut g = max_seats * V::PLAYER_SCALAR_WIDTH;
    scalars_out[g] = 1.0;
    scalars_out[g + 1] = 1.0;
    g += max_seats;

    scalars_out[g] = div_f32(state.break_pos, T::BREAK_TRACK_2P);
    scalars_out[g + 1] = div_usize_f32(state.donations, 5);
    scalars_out[g + 2] = div_usize_f32(state.deck.len(), 200);
    scalars_out[g + 3] = f32::from(state.final_turns.is_some());
    scalars_out[g + 4] = div_usize_f32(state.stack.len(), 4);
    g += 5;

    scalars_out[g] = f32::from(state.end_by == Some(me_idx as u8));
    scalars_out[g + 1] = f32::from(state.end_by == Some(opp_idx as u8));
    g += max_seats;

    for cont in Continent::ALL {
        scalars_out[g] = f32::from((state.partner_zoos_available & cont.bit()) != 0);
        g += 1;
    }
    for uni in University::BASE {
        scalars_out[g] = f32::from((state.universities_available & uni.bit()) != 0);
        g += 1;
    }
    for uni in University::ANIMAL {
        scalars_out[g] = f32::from(E::can_take_university(state, me_idx as u8, uni, false));
        g += 1;
    }
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_5.contains(&tile));
        g += 1;
    }
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_8.contains(&tile));
        g += 1;
    }
    for tile in ALL_BONUS_TILES {
        scalars_out[g] = f32::from(state.bonus_tiles_15.contains(&tile));
        g += 1;
    }

    let (fnums, rest) = scalars_out[g..g + 27].split_at_mut(14);
    write_frame_scalars(frame, fnums, rest);
    g += 27;

    scalars_out[g + me.zoo.map_id.oracle_onehot_idx()] = 1.0;
    scalars_out[g + 25 + opp.zoo.map_id.oracle_onehot_idx()] = 1.0;
    g += max_seats * 25;

    if let Some(la) = opp.last_action {
        let la_idx = match la {
            LastAction::Action(a) => a.idx(),
            LastAction::XToken => 5,
        };
        scalars_out[g + la_idx] = 1.0;
    }
    g += (max_seats - 1) * 6;

    if !state.discard.is_empty() {
        let mut sum = [0u32; 20];
        for &cid in &state.discard {
            let row = &V::CARD_SUMMARY[cid.index()];
            for k in 0..20 {
                sum[k] += row[k] as u32;
            }
        }
        for k in 0..20 {
            scalars_out[g + k] = (sum[k] as f32) / 20.0;
        }
        scalars_out[g + 20] = div_usize_f32(state.discard.len(), 50);
    }
    g += V::PRIV_SCALARS;

    if let Some(ref ad) = state.action_draft {
        scalars_out[g] = div_f32(ad.round as i32, 3);
        scalars_out[g + 1] = f32::from(ad.submitted[me_idx]);
        scalars_out[g + 2] = f32::from(ad.submitted[opp_idx]);
        let base_v = g + 1 + max_seats;
        for (vi, &var) in ActionCardVariant::ALL_20.iter().enumerate() {
            scalars_out[base_v + vi] = f32::from(ad.packets[me_idx].contains(&var));
            scalars_out[base_v + 20 + vi] = f32::from(ad.kept[me_idx].contains(&var));
            scalars_out[base_v + 40 + vi] = f32::from(ad.required[me_idx] == Some(var));
        }
    }
    g += 1 + max_seats + 60;

    for (s_i, pl) in [me, opp].into_iter().enumerate() {
        let base = g + s_i * 25;
        for a in ActionKind::ALL {
            let v = pl.action_variants[a.idx()] as usize;
            if v < 5 {
                scalars_out[base + a.idx() * 5 + v] = 1.0;
            }
        }
    }
    g += max_seats * 25;

    scalars_out[g] = 1.0;
    scalars_out[g + 1] = 1.0;
    scalars_out[g + 2] = 0.0;
    scalars_out[g + 3] = f32::from(state.turn_flags.discard_boost);
    scalars_out[g + 4] = f32::from(me.discard_boost_unlocked);
    scalars_out[g + 5] = f32::from(opp.discard_boost_unlocked);
    g += 4 + max_seats;
    debug_assert_eq!(g, cfg.total_scalars());

    // 2. Context words
    let parent_w = if state.stack.len() > 1 {
        let w = V::word_id(state.stack[state.stack.len() - 2].kind_str());
        if w == V::WORD_UNKNOWN {
            V::WORD_NONE
        } else {
            w
        }
    } else {
        V::WORD_NONE
    };
    context_out[0] = V::word_id(frame.kind_str());
    context_out[1] = parent_w;

    // 3. Pre-packed card tokens in exact ascending slice order (bit-exact with stable argsort!)
    let use_v18 = cfg.v18_housing || enc_v20;
    let se = cfg.set_extra_stride_v20(enc_v20);
    debug_assert_eq!(packed_card_ids_out.len(), pack_len);
    debug_assert_eq!(packed_slot_kind_out.len(), pack_len);
    debug_assert_eq!(packed_set_extras_out.len(), pack_len * se);
    packed_set_extras_out.fill(0.0);

    let mut slot_of = [0i16; V::N_CARDS];
    let mut p = 0usize;
    let display_hidden = matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. });

    // 3a. Hand (slice_kind = 0)
    let anim_up = me.is_upgraded(ActionKind::Animals);
    let spon_power = if !me.slots.is_empty() {
        me.action_power(ActionKind::Sponsors, data)
            + me.xtokens
            + i32::from(me.is_upgraded(ActionKind::Sponsors))
    } else {
        0
    };
    for &cid in me.hand.iter().take(24) {
        if cid.0 == 0 {
            continue;
        }
        packed_card_ids_out[p] = cid.0 as i16;
        packed_slot_kind_out[p] = 0;
        if slot_of[cid.index()] == 0 {
            slot_of[cid.index()] = (p + 1) as i16;
        }
        let card = data.card(cid);
        let (meets, affordable) = match card.card_type {
            CardType::Animal => (
                meets_marine_animal_reqs(me, cid, &me_icons, anim_up, data),
                card.cost <= me.money,
            ),
            CardType::Sponsor => (
                sponsors::meets_requirements(state, me_idx as u8, card, data),
                !me.slots.is_empty() && card.level <= spon_power,
            ),
            _ => (false, false),
        };
        packed_set_extras_out[p * se] = f32::from(meets);
        packed_set_extras_out[p * se + 1] = f32::from(affordable);
        p += 1;
    }

    // 3b. Zoo (me: slice_kind = 1, opp: slice_kind = 2)
    for (kind_id, pl) in [(1u8, me), (2u8, opp)] {
        for &cid in pl.zoo_cards.iter().take(48) {
            if cid.0 == 0 {
                continue;
            }
            packed_card_ids_out[p] = cid.0 as i16;
            packed_slot_kind_out[p] = kind_id;
            if slot_of[cid.index()] == 0 {
                slot_of[cid.index()] = (p + 1) as i16;
            }
            write_zoo_card_extras_row(
                pl,
                cid,
                use_v18,
                data,
                &mut packed_set_extras_out[p * se..(p + 1) * se],
            );
            p += 1;
        }
    }

    // 3c. Display (slice_kind = 3; omitted if display_hidden)
    if !display_hidden {
        let reachable = T::reputation_folders(me.reputation);
        for (folder, slot) in state.display.iter().enumerate() {
            if let Some(cid) = *slot {
                if cid.0 == 0 {
                    continue;
                }
                packed_card_ids_out[p] = cid.0 as i16;
                packed_slot_kind_out[p] = 3;
                if slot_of[cid.index()] == 0 {
                    slot_of[cid.index()] = (p + 1) as i16;
                }
                packed_set_extras_out[p * se] = div_usize_f32(folder + 1, 6);
                packed_set_extras_out[p * se + 1] = f32::from(folder < reachable);
                if let Some(owner) = state.display_mark_of(cid) {
                    packed_set_extras_out[p * se + 2] = f32::from(owner as usize == me_idx);
                    // RT-66: preserve v18 native prefix bit-identity across enc_v20=false/true.
                    let rel = ((me_idx as i32) - (owner as i32)) % (N_PLAYERS as i32);
                    packed_set_extras_out[p * se + 3] = rel as f32;
                }
                p += 1;
            }
        }
    }

    // 3d. Projects (slice_kind = 4, max 12)
    for &cid in state
        .base_projects
        .iter()
        .chain(state.projects.iter())
        .take(12)
    {
        if cid.0 == 0 {
            continue;
        }
        packed_card_ids_out[p] = cid.0 as i16;
        packed_slot_kind_out[p] = 4;
        if slot_of[cid.index()] == 0 {
            slot_of[cid.index()] = (p + 1) as i16;
        }
        let total_slots = data
            .card(cid)
            .project
            .as_ref()
            .map_or(0, |pr| pr.slots.len());
        let slots = state.project_tokens_of(cid);
        let (mut n_me, mut n_opp, mut n_blk, mut n_taken) = (0usize, 0usize, 0usize, 0usize);
        for s in slots.into_iter().flatten() {
            n_taken += 1;
            match s {
                ProjectSlotOwner::Player(pl_i) if pl_i as usize == me_idx => n_me += 1,
                ProjectSlotOwner::Player(_) => n_opp += 1,
                ProjectSlotOwner::Blocked => n_blk += 1,
            }
        }
        packed_set_extras_out[p * se] = n_me as f32;
        packed_set_extras_out[p * se + 1] = n_opp as f32;
        packed_set_extras_out[p * se + 2] = n_blk as f32;
        packed_set_extras_out[p * se + 3] = total_slots.saturating_sub(n_taken) as f32;
        if enc_v20 {
            write_project_v20_tiers(
                state,
                cid,
                me_idx,
                data,
                &mut packed_set_extras_out[p * se + V::SET_EXTRA_V18..p * se + V::SET_EXTRA_V20],
            );
        }
        p += 1;
    }

    // 3e. Final scoring cards (slice_kind = 5, max 5)
    for &cid in me.final_cards.iter().take(5) {
        if cid.0 == 0 {
            continue;
        }
        packed_card_ids_out[p] = cid.0 as i16;
        packed_slot_kind_out[p] = 5;
        if slot_of[cid.index()] == 0 {
            slot_of[cid.index()] = (p + 1) as i16;
        }
        let (cur_cons, val_opt) = scoring::final_conservation_and_value(state, me_idx, cid, data);
        let progress = match data.card(cid).endgame.as_ref().map(|e| &e.scoring) {
            Some(EndgameScoringSpec::Threshold(thresholds)) if val_opt.is_some() => {
                let max_t = thresholds.iter().map(|&(m, _)| m).max().unwrap_or(1).max(1);
                ((val_opt.unwrap() as f64) / (max_t as f64)).clamp(0.0, 1.0) as f32
            }
            _ => ((cur_cons as f64) / 4.0).clamp(0.0, 1.0) as f32,
        };
        packed_set_extras_out[p * se] = div_f32(cur_cons, 4);
        packed_set_extras_out[p * se + 1] = progress;
        p += 1;
    }

    // 3f. Other known hand (slice_kind = 6, max 24)
    if !opp.public_hand.is_empty() {
        let mut seen = [false; V::N_CARDS];
        for &c in &opp.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &me.zoo_cards {
            seen[c.index()] = true;
        }
        for &c in &state.discard {
            seen[c.index()] = true;
        }
        for &c in &me.hand {
            seen[c.index()] = true;
        }
        for &c in &me.final_cards {
            seen[c.index()] = true;
        }
        for c in state.display.iter().flatten() {
            seen[c.index()] = true;
        }
        for &c in &state.base_projects {
            seen[c.index()] = true;
        }
        for &c in &state.projects {
            seen[c.index()] = true;
        }
        let mut k = 0usize;
        for &c in &opp.public_hand {
            if c.0 > 0 && !seen[c.index()] && k < 24 {
                packed_card_ids_out[p] = c.0 as i16;
                packed_slot_kind_out[p] = 6;
                if slot_of[c.index()] == 0 {
                    slot_of[c.index()] = (p + 1) as i16;
                }
                p += 1;
                k += 1;
            }
        }
    }

    // 3g. Stored cards (slice_kind = 7, max 3; Plan 11 Caves)
    for &cid in me.stored_cards.iter().take(3) {
        if cid.0 == 0 {
            continue;
        }
        packed_card_ids_out[p] = cid.0 as i16;
        packed_slot_kind_out[p] = 7;
        if slot_of[cid.index()] == 0 {
            slot_of[cid.index()] = (p + 1) as i16;
        }
        p += 1;
    }

    debug_assert!(
        p <= pack_len,
        "packed count {p} exceeded pack_len {pack_len}"
    );
    if p < pack_len {
        packed_card_ids_out[p..pack_len].fill(0);
        packed_slot_kind_out[p..pack_len].fill(PACKED_SLOT_KIND_PAD);
    }

    // 4. Compact maps
    maps_dyn_out.fill(0);
    let cell_f = cfg.cell_feature_stride_v20(enc_v20);
    let cell_stride = V::N_CELLS * cell_f;
    write_map_dyn(me, data, cell_f, &mut maps_dyn_out[0..cell_stride]);
    write_map_dyn(
        opp,
        data,
        cell_f,
        &mut maps_dyn_out[cell_stride..2 * cell_stride],
    );
    maps_bid_out[0] = me.zoo.map_id.oracle_board_id();
    maps_bid_out[1] = opp.zoo.map_id.oracle_board_id();

    // 5. Privileged features (completely untouched when !cfg.privileged or priv_out is None!)
    if cfg.privileged {
        if let Some((priv_sets_out, priv_pos_out, priv_scalars_out)) = priv_out {
            priv_sets_out.fill(0);
            priv_pos_out.fill(0.0);
            priv_scalars_out.fill(0.0);
            for (i, &cid) in opp.hand.iter().take(24).enumerate() {
                priv_sets_out[PRIV_OTHER_HAND + i] = cid.0 as i16;
            }
            for (i, &cid) in opp.final_cards.iter().take(2).enumerate() {
                priv_sets_out[PRIV_OTHER_FINAL + i] = cid.0 as i16;
            }
            let dk_len = state.deck.len();
            let n_next = dk_len.min(12);
            for i in 0..n_next {
                let cid = state.deck[dk_len - 1 - i];
                priv_sets_out[PRIV_DECK_NEXT + i] = cid.0 as i16;
                priv_pos_out[PRIV_DECK_NEXT + i] = ((i + 1) as f32) / (n_next as f32);
            }
            if dk_len > 12 {
                let mut sum = [0u32; 20];
                for &cid in &state.deck[..dk_len - 12] {
                    let row = &V::CARD_SUMMARY[cid.index()];
                    for k in 0..20 {
                        sum[k] += row[k] as u32;
                    }
                }
                for k in 0..20 {
                    priv_scalars_out[k] = (sum[k] as f32) / 50.0;
                }
            }
            priv_scalars_out[20] = div_usize_f32(dk_len, 200);
        }
    }

    // 6. Option rows + remapped option_packed_slots + option_build_cat + owner
    if let Some(po) = options_out {
        let n = po.options.len();
        let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);
        po.words.fill(0);
        po.cards.fill(0);
        po.numbers.fill(0.0);
        po.owner.fill(po.batch_idx as i32);
        let cell_row_len = V::MAX_OPTION_CELLS;
        for (i, opt) in po.options.iter().enumerate() {
            let w_sl = &mut po.words[i * 3..(i + 1) * 3];
            let c_sl = &mut po.cards[i * 5..(i + 1) * 5];
            let n_full = &mut po.numbers[i * opt_num_stride..(i + 1) * opt_num_stride];
            let cl_sl = &mut po.cell_ids[i * cell_row_len..(i + 1) * cell_row_len];
            encode_option_row(
                state,
                frame,
                opt,
                true,
                enc_v20,
                w_sl,
                c_sl,
                &mut n_full[..V::OPTION_NUMBERS],
                cl_sl,
            );
            if enc_v20 {
                write_build_option_v20(
                    state,
                    frame,
                    opt,
                    data,
                    &mut n_full[V::OPTION_NUMBERS..V::OPT_NUMBERS_V20],
                );
            }
            let s_sl = &mut po.packed_slots[i * 5..(i + 1) * 5];
            for j in 0..5 {
                s_sl[j] = slot_of[c_sl[j] as usize];
            }
            po.build_cat[i] = option_build_cat(opt);
        }
        debug_assert_eq!(po.build_cat.len(), n);
    }

    if let Some(vg) = v20_global_out {
        encode_v20_global(state, data, vg);
    }

    p
}

/// Zero-copy parallel packed batch encoder using caller-provided contiguous staging buffers.
/// When called inside an existing `rayon::ThreadPool::install`, reuses those already-awake threads
/// with zero extra barrier overhead!
pub fn encode_batch_packed_into(
    items: &[(&GameState, &[ActionKey])],
    cfg: EncodeConfig,
    data: &GameData,
    state_bufs: &mut PackedStateBuffers<'_>,
    opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
) -> Result<PackedEncodeResult, String> {
    encode_batch_packed_v20_into(items, cfg, false, data, state_bufs, opt_bufs, None)
}

/// Zero-copy parallel packed batch encoder with opt-in `v20` additive suffix extensions.
/// When `enc_v20 == false`, bit-identical to `encode_batch_packed_into`.
#[allow(clippy::too_many_arguments)]
pub fn encode_batch_packed_v20_into(
    items: &[(&GameState, &[ActionKey])],
    mut cfg: EncodeConfig,
    enc_v20: bool,
    data: &GameData,
    state_bufs: &mut PackedStateBuffers<'_>,
    mut opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
    mut v20_global_out: Option<&mut [f32]>,
) -> Result<PackedEncodeResult, String> {
    if enc_v20 {
        cfg.v18_housing = true;
    }
    let b = items.len();
    if b == 0 {
        return Ok(PackedEncodeResult {
            batch_size: 0,
            total_options: 0,
            pack_len: 1,
        });
    }
    let n_scalars = cfg.total_scalars();
    let se_stride = cfg.set_extra_stride_v20(enc_v20);
    let map_dyn_len = cfg.max_seats * V::N_CELLS * cfg.cell_feature_stride_v20(enc_v20);
    let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);
    let need_opts = opt_bufs.is_some();

    let mut offsets = Vec::with_capacity(if need_opts { b } else { 0 });
    let mut total_options = 0usize;
    let mut pack_len = 1usize;

    for (bi, &(st, opts)) in items.iter().enumerate() {
        let p = count_present_set_slots(st);
        if p > pack_len {
            pack_len = p;
        }
        if need_opts {
            offsets.push(total_options);
            total_options += opts.len();
            if let Some(ref mut ob) = opt_bufs {
                if bi < ob.counts.len() {
                    ob.counts[bi] = opts.len() as i32;
                }
            }
        }
    }
    pack_len = pack_len.clamp(1, cfg.n_set_slots());

    // Validate all caller buffer capacities BEFORE writing anything!
    if state_bufs.scalars.len() < b * n_scalars {
        return Err(format!(
            "buffer 'scalars' too small: len={} < needed={}",
            state_bufs.scalars.len(),
            b * n_scalars
        ));
    }
    if state_bufs.context.len() < b * 2 {
        return Err(format!(
            "buffer 'context' too small: len={} < needed={}",
            state_bufs.context.len(),
            b * 2
        ));
    }
    if state_bufs.packed_card_ids.len() < b * pack_len {
        return Err(format!(
            "buffer 'packed_card_ids' too small: len={} < needed={}",
            state_bufs.packed_card_ids.len(),
            b * pack_len
        ));
    }
    if state_bufs.packed_set_extras.len() < b * pack_len * se_stride {
        return Err(format!(
            "buffer 'packed_set_extras' too small: len={} < needed={}",
            state_bufs.packed_set_extras.len(),
            b * pack_len * se_stride
        ));
    }
    if state_bufs.packed_slot_kind.len() < b * pack_len {
        return Err(format!(
            "buffer 'packed_slot_kind' too small: len={} < needed={}",
            state_bufs.packed_slot_kind.len(),
            b * pack_len
        ));
    }
    if state_bufs.maps_dyn.len() < b * map_dyn_len {
        return Err(format!(
            "buffer 'maps_dyn' too small: len={} < needed={}",
            state_bufs.maps_dyn.len(),
            b * map_dyn_len
        ));
    }
    if state_bufs.maps_bid.len() < b * cfg.max_seats {
        return Err(format!(
            "buffer 'maps_bid' too small: len={} < needed={}",
            state_bufs.maps_bid.len(),
            b * cfg.max_seats
        ));
    }
    let write_priv = cfg.privileged
        && state_bufs.priv_sets.is_some()
        && state_bufs.priv_positions.is_some()
        && state_bufs.priv_scalars.is_some();
    if cfg.privileged && !write_priv {
        return Err(
            "privileged=true requires priv_sets, priv_positions, and priv_scalars buffers"
                .to_string(),
        );
    }
    if write_priv {
        let ps_len = state_bufs.priv_sets.as_ref().unwrap().len();
        let pp_len = state_bufs.priv_positions.as_ref().unwrap().len();
        let pc_len = state_bufs.priv_scalars.as_ref().unwrap().len();
        if ps_len < b * V::PRIV_SLOTS {
            return Err(format!(
                "buffer 'priv_sets' too small: len={ps_len} < needed={}",
                b * V::PRIV_SLOTS
            ));
        }
        if pp_len < b * V::PRIV_SLOTS {
            return Err(format!(
                "buffer 'priv_positions' too small: len={pp_len} < needed={}",
                b * V::PRIV_SLOTS
            ));
        }
        if pc_len < b * V::PRIV_SCALARS {
            return Err(format!(
                "buffer 'priv_scalars' too small: len={pc_len} < needed={}",
                b * V::PRIV_SCALARS
            ));
        }
    }

    if let Some(ref ob) = opt_bufs {
        if ob.counts.len() < b {
            return Err(format!(
                "buffer 'counts' too small: len={} < needed={b}",
                ob.counts.len()
            ));
        }
        if ob.option_words.len() < total_options * 3 {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_words.len() / 3
            ));
        }
        if ob.option_cards.len() < total_options * 5 {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_cards.len() / 5
            ));
        }
        if ob.option_numbers.len() < total_options * opt_num_stride {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_numbers.len() / opt_num_stride
            ));
        }
        if ob.option_cell_ids.len() < total_options * V::MAX_OPTION_CELLS {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_cell_ids.len() / V::MAX_OPTION_CELLS
            ));
        }
        if ob.option_packed_slots.len() < total_options * 5 {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_packed_slots.len() / 5
            ));
        }
        if ob.option_build_cat.len() < total_options {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.option_build_cat.len()
            ));
        }
        if ob.owner.len() < total_options {
            return Err(format!(
                "option buffer overflow: M={total_options} > max_options={}",
                ob.owner.len()
            ));
        }
    }

    struct SendPtr<T>(*mut T);
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    let p_sc = SendPtr(state_bufs.scalars.as_mut_ptr());
    let p_cx = SendPtr(state_bufs.context.as_mut_ptr());
    let p_pcid = SendPtr(state_bufs.packed_card_ids.as_mut_ptr());
    let p_pse = SendPtr(state_bufs.packed_set_extras.as_mut_ptr());
    let p_psk = SendPtr(state_bufs.packed_slot_kind.as_mut_ptr());
    let p_md = SendPtr(state_bufs.maps_dyn.as_mut_ptr());
    let p_mb = SendPtr(state_bufs.maps_bid.as_mut_ptr());
    let p_ps = SendPtr(
        state_bufs
            .priv_sets
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
    );
    let p_pp = SendPtr(
        state_bufs
            .priv_positions
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
    );
    let p_pc = SendPtr(
        state_bufs
            .priv_scalars
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
    );
    let write_v20_global = if let Some(ref vg) = v20_global_out {
        if vg.len() < b * V::V20_GLOBAL_DIM {
            return Err(format!(
                "buffer 'v20_global' too small: len={} < needed={}",
                vg.len(),
                b * V::V20_GLOBAL_DIM
            ));
        }
        enc_v20
    } else {
        false
    };
    let p_vg = SendPtr(
        v20_global_out
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
    );

    let (p_ow, p_oc, p_on, p_ol, p_os, p_obc, p_own) = match opt_bufs.as_mut() {
        Some(ob) => (
            SendPtr(ob.option_words.as_mut_ptr()),
            SendPtr(ob.option_cards.as_mut_ptr()),
            SendPtr(ob.option_numbers.as_mut_ptr()),
            SendPtr(ob.option_cell_ids.as_mut_ptr()),
            SendPtr(ob.option_packed_slots.as_mut_ptr()),
            SendPtr(ob.option_build_cat.as_mut_ptr()),
            SendPtr(ob.owner.as_mut_ptr()),
        ),
        None => (
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
            SendPtr(std::ptr::null_mut()),
        ),
    };

    let work = |bi: usize| {
        let (st, opts) = items[bi];
        // SAFETY: Every `bi in 0..b` writes strictly disjoint non-overlapping sub-slices.
        unsafe {
            let _ = (
                &p_sc, &p_cx, &p_pcid, &p_pse, &p_psk, &p_md, &p_mb, &p_ps, &p_pp, &p_pc, &p_vg,
                &p_ow, &p_oc, &p_on, &p_ol, &p_os, &p_obc, &p_own,
            );
            let priv_tuple = if write_priv {
                Some((
                    std::slice::from_raw_parts_mut(p_ps.0.add(bi * V::PRIV_SLOTS), V::PRIV_SLOTS),
                    std::slice::from_raw_parts_mut(p_pp.0.add(bi * V::PRIV_SLOTS), V::PRIV_SLOTS),
                    std::slice::from_raw_parts_mut(
                        p_pc.0.add(bi * V::PRIV_SCALARS),
                        V::PRIV_SCALARS,
                    ),
                ))
            } else {
                None
            };
            let opt_tuple = if need_opts {
                let off = offsets[bi];
                let n = opts.len();
                Some(PackedOneOptions {
                    batch_idx: bi,
                    options: opts,
                    words: std::slice::from_raw_parts_mut(p_ow.0.add(off * 3), n * 3),
                    cards: std::slice::from_raw_parts_mut(p_oc.0.add(off * 5), n * 5),
                    numbers: std::slice::from_raw_parts_mut(
                        p_on.0.add(off * opt_num_stride),
                        n * opt_num_stride,
                    ),
                    cell_ids: std::slice::from_raw_parts_mut(
                        p_ol.0.add(off * V::MAX_OPTION_CELLS),
                        n * V::MAX_OPTION_CELLS,
                    ),
                    packed_slots: std::slice::from_raw_parts_mut(p_os.0.add(off * 5), n * 5),
                    build_cat: std::slice::from_raw_parts_mut(p_obc.0.add(off), n),
                    owner: std::slice::from_raw_parts_mut(p_own.0.add(off), n),
                })
            } else {
                None
            };
            let vg_opt = if write_v20_global {
                Some(std::slice::from_raw_parts_mut(
                    p_vg.0.add(bi * V::V20_GLOBAL_DIM),
                    V::V20_GLOBAL_DIM,
                ))
            } else {
                None
            };
            encode_one_packed_into_v20(
                st,
                pack_len,
                cfg,
                enc_v20,
                data,
                std::slice::from_raw_parts_mut(p_sc.0.add(bi * n_scalars), n_scalars),
                std::slice::from_raw_parts_mut(p_cx.0.add(bi * 2), 2),
                std::slice::from_raw_parts_mut(p_pcid.0.add(bi * pack_len), pack_len),
                std::slice::from_raw_parts_mut(
                    p_pse.0.add(bi * pack_len * se_stride),
                    pack_len * se_stride,
                ),
                std::slice::from_raw_parts_mut(p_psk.0.add(bi * pack_len), pack_len),
                std::slice::from_raw_parts_mut(p_md.0.add(bi * map_dyn_len), map_dyn_len),
                std::slice::from_raw_parts_mut(p_mb.0.add(bi * cfg.max_seats), cfg.max_seats),
                priv_tuple,
                opt_tuple,
                vg_opt,
            );
        }
    };

    if b < 16 {
        for bi in 0..b {
            work(bi);
        }
    } else {
        (0..b).into_par_iter().for_each(work);
    }

    Ok(PackedEncodeResult {
        batch_size: b,
        total_options,
        pack_len,
    })
}
