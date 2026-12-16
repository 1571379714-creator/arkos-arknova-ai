//! Fixed numeric tables and constants matching `arknova/tables.py` (2p Marine Worlds).

use crate::ids::ResourceKind;

pub const START_MONEY: i32 = 25;
pub const MAX_XTOKENS: i32 = 5;
pub const HAND_LIMIT: usize = 3;
pub const HAND_LIMIT_UNIVERSITY: usize = 5;
pub const BUILD_COST_PER_SPACE: i32 = 2;
pub const PARTNER_ZOO_DISCOUNT: i32 = 3;
pub const FULL_COVER_APPEAL: i32 = 7;
pub const DISPLAY_SIZE: usize = 6;
pub const MAX_WORKERS: u8 = 4;
pub const MAX_PARTNER_ZOOS: usize = 4;
pub const SETUP_DRAW: usize = 8;
pub const SETUP_KEEP: usize = 4;

pub const BREAK_TRACK_2P: i32 = 9;
pub const PROJECTS_ABOVE_BOARD_2P: usize = 2;
pub const BASE_PROJECTS_2P: usize = 3;

#[inline]
pub const fn break_track(n_players: usize) -> i32 {
    match n_players {
        1 | 2 => 9,
        3 => 12,
        4 => 15,
        _ => 9,
    }
}

#[inline]
pub const fn projects_above_board(n_players: usize) -> usize {
    match n_players {
        1 | 2 => 2,
        3 => 3,
        4 => 4,
        _ => 2,
    }
}

#[inline]
pub const fn base_projects(n_players: usize) -> usize {
    match n_players {
        1 | 2 | 3 => 3,
        4 => 4,
        _ => 3,
    }
}

pub const ANIMALS_II_REPUTATION_STRENGTH: i32 = 5;
pub const TASK_REPUTATION_GAIN: i32 = 2;
pub const DONATION_COSTS_2P: [i32; 4] = [2, 5, 7, 10];
pub const DONATION_COSTS_34P: [i32; 7] = [2, 5, 5, 7, 7, 10, 10];
pub const DONATION_FINAL_COST: i32 = 12;

#[inline]
pub const fn donation_costs(n_players: usize) -> &'static [i32] {
    if n_players == 2 {
        &DONATION_COSTS_2P
    } else {
        &DONATION_COSTS_34P
    }
}

pub const REPUTATION_MAX: i32 = 15;
pub const REPUTATION_CAP_WITHOUT_CARDS_II: i32 = 9;

pub const CONSERVATION_UPGRADE_OR_WORKER: i32 = 2;
pub const CONSERVATION_TILE_SPACES: [i32; 2] = [5, 8];
pub const CONSERVATION_TILE_MONEY: i32 = 5;
pub const CONSERVATION_FINAL_CARD_DISCARD: i32 = 10;

pub const INTERACTIVE_MIN_APPEAL: i32 = 5;
pub const VENOM_COST: i32 = 2;
pub const CONSTRICTION_PENALTY: i32 = 2;
pub const SUN_BATHING_PRICE: i32 = 4;
pub const POUCH_APPEAL: i32 = 2;
pub const VETERINARIAN_PROJECT_VALUE: i32 = 4;

/// `(draw, discard, may_snap)` by strength 1..=5 (`upgraded = false/true`).
pub const CARDS_TABLE_I: [(usize, usize, bool); 5] = [
    (1, 1, false),
    (1, 0, false),
    (2, 1, false),
    (2, 0, false),
    (3, 1, true),
];
pub const CARDS_TABLE_II: [(usize, usize, bool); 5] = [
    (1, 0, false),
    (2, 1, false),
    (2, 0, true),
    (3, 1, true),
    (4, 1, true),
];

pub const ANIMALS_TABLE_I: [usize; 5] = [0, 1, 1, 1, 2];
pub const ANIMALS_TABLE_II: [usize; 5] = [1, 1, 2, 2, 2];

const INCOME_THRESHOLDS: [(i32, i32); 33] = [
    (0, 5),
    (1, 6),
    (2, 7),
    (3, 8),
    (4, 9),
    (5, 10),
    (7, 11),
    (9, 12),
    (11, 13),
    (13, 14),
    (15, 15),
    (17, 16),
    (20, 17),
    (23, 18),
    (26, 19),
    (29, 20),
    (32, 21),
    (36, 22),
    (40, 23),
    (44, 24),
    (48, 25),
    (52, 26),
    (56, 27),
    (61, 28),
    (66, 29),
    (71, 30),
    (76, 31),
    (81, 32),
    (86, 33),
    (91, 34),
    (96, 35),
    (102, 36),
    (108, 37),
];

#[inline]
pub fn appeal_income(appeal: i32) -> i32 {
    let mut income = INCOME_THRESHOLDS[0].1;
    for &(threshold, money) in &INCOME_THRESHOLDS {
        if appeal >= threshold {
            income = money;
        } else {
            break;
        }
    }
    income
}

#[inline]
pub fn target_appeal(conservation: i32) -> i32 {
    let c = conservation.max(0);
    let label = if c <= 10 {
        2 * c - 14
    } else {
        6 + 3 * (c - 10)
    };
    100 - label
}

#[inline]
pub fn victory_points(appeal: i32, conservation: i32) -> i32 {
    appeal - target_appeal(conservation)
}

#[inline]
pub fn reputation_folders(reputation: i32) -> usize {
    for (idx, &top) in [1, 3, 6, 9, 12, 15].iter().enumerate() {
        if reputation <= top {
            return idx + 1;
        }
    }
    6
}

#[inline]
pub fn folder_reputation(folder: usize) -> i32 {
    if folder <= 1 {
        0
    } else {
        [1, 3, 6, 9, 12][folder - 2] + 1
    }
}

#[inline]
pub const fn reputation_bonus(reputation: i32) -> Option<ResourceKind> {
    match reputation {
        5 => Some(ResourceKind::Upgrade),
        8 => Some(ResourceKind::Worker),
        10 | 13 => Some(ResourceKind::Card),
        11 | 14 => Some(ResourceKind::Conservation),
        12 | 15 => Some(ResourceKind::XToken),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_tables_exact() {
        assert_eq!(appeal_income(0), 5);
        assert_eq!(appeal_income(6), 10);
        assert_eq!(appeal_income(108), 37);
        assert_eq!(appeal_income(150), 37);
        assert_eq!(target_appeal(0), 114);
        assert_eq!(target_appeal(10), 94);
        assert_eq!(target_appeal(11), 91);
        assert_eq!(victory_points(94, 10), 0);
        assert_eq!(reputation_folders(1), 1);
        assert_eq!(reputation_folders(2), 2);
        assert_eq!(reputation_folders(4), 3);
        assert_eq!(reputation_folders(15), 6);
        assert_eq!(folder_reputation(1), 0);
        assert_eq!(folder_reputation(2), 2);
        assert_eq!(folder_reputation(6), 13);
        assert_eq!(reputation_bonus(5), Some(ResourceKind::Upgrade));
        assert_eq!(reputation_bonus(15), Some(ResourceKind::XToken));
    }
}
