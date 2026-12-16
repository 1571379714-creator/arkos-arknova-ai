//! Compact Copy IDs and enums used throughout `arknova-core` (zero String comparisons on hot paths).

use serde::{Deserialize, Serialize};

/// 1-based card index matching `arknova.rl.encode.CARD_INDEX` (`0 = None`, `1..=299`).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct CardId(pub u16);

impl CardId {
    pub const NONE: Self = Self(0);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// 0..57 hex index matching `sorted(MAP0.cells)`.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct CellId(pub u8);

impl CellId {
    pub const INVALID: u8 = 0xFF;

    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self.0 as u32)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into `Zoo::buildings`.
pub type BldgId = u8;

pub const N_CELLS: usize = 58;
pub const N_CARDS: usize = 300; // 0 = None, 1..=299
pub const MAX_PLAYERS: usize = 4;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Ruleset {
    Base = 0,
    #[default]
    Marine = 1,
}

impl Ruleset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "base" => Some(Self::Base),
            "marine" => Some(Self::Marine),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Marine => "marine",
        }
    }
}

pub const PROMO_ARCADE: u8 = 1 << 0;
pub const PROMO_DICE_TOWER_2024: u8 = 1 << 1;
pub const PROMO_ALL: u8 = PROMO_ARCADE | PROMO_DICE_TOWER_2024;

pub fn parse_promo_packs_mask(spec: &str) -> Result<u8, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Ok(0);
    }
    let mut mask = 0u8;
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        match t.to_ascii_lowercase().as_str() {
            "none" => {}
            "all" => return Ok(PROMO_ALL),
            "arcade" => mask |= PROMO_ARCADE,
            "dice-tower-2024" => mask |= PROMO_DICE_TOWER_2024,
            other => return Err(format!("unknown promo pack '{other}'")),
        }
    }
    Ok(mask)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum ActionKind {
    Animals = 0,
    Build = 1,
    Cards = 2,
    Association = 3,
    Sponsors = 4,
}

impl ActionKind {
    /// Exact order of `tables.ACTIONS`: `["animals", "build", "cards", "association", "sponsors"]`.
    pub const ALL: [Self; 5] = [
        Self::Animals,
        Self::Build,
        Self::Cards,
        Self::Association,
        Self::Sponsors,
    ];

    /// Lexicographical order by action name: `["animals", "association", "build", "cards", "sponsors"]`.
    pub const ALL_LEX: [Self; 5] = [
        Self::Animals,
        Self::Association,
        Self::Build,
        Self::Cards,
        Self::Sponsors,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Animals => "animals",
            Self::Build => "build",
            Self::Cards => "cards",
            Self::Association => "association",
            Self::Sponsors => "sponsors",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "animals" => Some(Self::Animals),
            "build" => Some(Self::Build),
            "cards" => Some(Self::Cards),
            "association" => Some(Self::Association),
            "sponsors" => Some(Self::Sponsors),
            _ => None,
        }
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

/// Physical drafted action card (`"animals_1"` .. `"sponsors_4"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ActionCardVariant {
    pub action: ActionKind,
    pub variant: u8, // 1..=4
}

impl ActionCardVariant {
    /// Exact order of `draft.VARIANTS`: `for action in T.ACTIONS for i in range(1, 5)`.
    pub const ALL_20: [Self; 20] = [
        Self {
            action: ActionKind::Animals,
            variant: 1,
        },
        Self {
            action: ActionKind::Animals,
            variant: 2,
        },
        Self {
            action: ActionKind::Animals,
            variant: 3,
        },
        Self {
            action: ActionKind::Animals,
            variant: 4,
        },
        Self {
            action: ActionKind::Build,
            variant: 1,
        },
        Self {
            action: ActionKind::Build,
            variant: 2,
        },
        Self {
            action: ActionKind::Build,
            variant: 3,
        },
        Self {
            action: ActionKind::Build,
            variant: 4,
        },
        Self {
            action: ActionKind::Cards,
            variant: 1,
        },
        Self {
            action: ActionKind::Cards,
            variant: 2,
        },
        Self {
            action: ActionKind::Cards,
            variant: 3,
        },
        Self {
            action: ActionKind::Cards,
            variant: 4,
        },
        Self {
            action: ActionKind::Association,
            variant: 1,
        },
        Self {
            action: ActionKind::Association,
            variant: 2,
        },
        Self {
            action: ActionKind::Association,
            variant: 3,
        },
        Self {
            action: ActionKind::Association,
            variant: 4,
        },
        Self {
            action: ActionKind::Sponsors,
            variant: 1,
        },
        Self {
            action: ActionKind::Sponsors,
            variant: 2,
        },
        Self {
            action: ActionKind::Sponsors,
            variant: 3,
        },
        Self {
            action: ActionKind::Sponsors,
            variant: 4,
        },
    ];

    pub const fn as_str(self) -> &'static str {
        match (self.action, self.variant) {
            (ActionKind::Animals, 1) => "animals_1",
            (ActionKind::Animals, 2) => "animals_2",
            (ActionKind::Animals, 3) => "animals_3",
            (ActionKind::Animals, 4) => "animals_4",
            (ActionKind::Build, 1) => "build_1",
            (ActionKind::Build, 2) => "build_2",
            (ActionKind::Build, 3) => "build_3",
            (ActionKind::Build, 4) => "build_4",
            (ActionKind::Cards, 1) => "cards_1",
            (ActionKind::Cards, 2) => "cards_2",
            (ActionKind::Cards, 3) => "cards_3",
            (ActionKind::Cards, 4) => "cards_4",
            (ActionKind::Association, 1) => "association_1",
            (ActionKind::Association, 2) => "association_2",
            (ActionKind::Association, 3) => "association_3",
            (ActionKind::Association, 4) => "association_4",
            (ActionKind::Sponsors, 1) => "sponsors_1",
            (ActionKind::Sponsors, 2) => "sponsors_2",
            (ActionKind::Sponsors, 3) => "sponsors_3",
            (ActionKind::Sponsors, 4) => "sponsors_4",
            _ => "invalid",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let (a, v) = s.split_once('_')?;
        let action = ActionKind::parse(a)?;
        let variant: u8 = v.parse().ok()?;
        if (1..=4).contains(&variant) {
            Some(Self { action, variant })
        } else {
            None
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum AssocTask {
    Reputation = 0,
    PartnerZoo = 1,
    University = 2,
    Project = 3,
}

impl AssocTask {
    /// Exact iteration order of `tables.TASK_VALUE`.
    pub const ALL: [Self; 4] = [
        Self::Reputation,
        Self::PartnerZoo,
        Self::University,
        Self::Project,
    ];

    /// Lexicographical order by task string for JSON snapshot serialization.
    pub const ALL_LEX: [Self; 4] = [
        Self::PartnerZoo,
        Self::Project,
        Self::Reputation,
        Self::University,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reputation => "reputation",
            Self::PartnerZoo => "partner_zoo",
            Self::University => "university",
            Self::Project => "project",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "reputation" => Some(Self::Reputation),
            "partner_zoo" => Some(Self::PartnerZoo),
            "university" => Some(Self::University),
            "project" => Some(Self::Project),
            _ => None,
        }
    }

    #[inline]
    pub const fn value(self) -> i32 {
        match self {
            Self::Reputation => 2,
            Self::PartnerZoo => 3,
            Self::University => 4,
            Self::Project => 5,
        }
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LastAction {
    Action(ActionKind),
    XToken,
}

impl LastAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Action(a) => a.as_str(),
            Self::XToken => "xtoken",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WazaKind {
    Small,
    Large,
}

impl WazaKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Large => "large",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SupportRow {
    Base,
    Published,
}

impl SupportRow {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Published => "published",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ResourceKind {
    Money = 0,
    Appeal = 1,
    Conservation = 2,
    Reputation = 3,
    XToken = 4,
    Worker = 5,
    Upgrade = 6,
    Card = 7,
    Clever = 8,
    Enclosure = 9,
    Kiosk = 10,
    SpecialEnclosure = 11,
    Multiplier = 12,
    PartnerZoo = 13,
    University = 14,
    SponsorForMoney = 15,
}

impl ResourceKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "money" | "reef_money" => Some(Self::Money),
            "appeal" => Some(Self::Appeal),
            "conservation" | "conservation_point" => Some(Self::Conservation),
            "reputation" => Some(Self::Reputation),
            "xtoken" | "x_tokens" => Some(Self::XToken),
            "worker" => Some(Self::Worker),
            "upgrade" => Some(Self::Upgrade),
            "card" => Some(Self::Card),
            "clever" => Some(Self::Clever),
            "enclosure" => Some(Self::Enclosure),
            "kiosk" => Some(Self::Kiosk),
            "special_enclosure" => Some(Self::SpecialEnclosure),
            "multiplier" => Some(Self::Multiplier),
            "partner_zoo" => Some(Self::PartnerZoo),
            "university" => Some(Self::University),
            "sponsor_for_money" => Some(Self::SponsorForMoney),
            _ => None,
        }
    }
}

/// 16 zoo icons matching `encode.ICONS` order exactly.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum Icon {
    Africa = 0,
    Americas = 1,
    Asia = 2,
    Australia = 3,
    Europe = 4,
    Bear = 5,
    Bird = 6,
    Herbivore = 7,
    Pet = 8,
    Predator = 9,
    Primate = 10,
    Reptile = 11,
    Rock = 12,
    Science = 13,
    Water = 14,
    SeaAnimal = 15,
}

impl Icon {
    pub const COUNT: usize = 16;
    pub const ALL: [Self; 16] = [
        Self::Africa,
        Self::Americas,
        Self::Asia,
        Self::Australia,
        Self::Europe,
        Self::Bear,
        Self::Bird,
        Self::Herbivore,
        Self::Pet,
        Self::Predator,
        Self::Primate,
        Self::Reptile,
        Self::Rock,
        Self::Science,
        Self::Water,
        Self::SeaAnimal,
    ];
    pub const CONTINENTS: [Self; 5] = [
        Self::Africa,
        Self::Americas,
        Self::Asia,
        Self::Australia,
        Self::Europe,
    ];
    pub const BASE_ANIMAL_CATEGORIES: [Self; 7] = [
        Self::Bird,
        Self::Herbivore,
        Self::Predator,
        Self::Primate,
        Self::Reptile,
        Self::Bear,
        Self::Pet,
    ];
    pub const ANIMAL_ICONS: [Self; 8] = [
        Self::Bird,
        Self::Herbivore,
        Self::Predator,
        Self::Primate,
        Self::Reptile,
        Self::Bear,
        Self::Pet,
        Self::SeaAnimal,
    ];
    pub const BASE_ZOO_ICONS: [Self; 12] = [
        Self::Africa,
        Self::Americas,
        Self::Asia,
        Self::Australia,
        Self::Europe,
        Self::Bird,
        Self::Herbivore,
        Self::Predator,
        Self::Primate,
        Self::Reptile,
        Self::Bear,
        Self::Pet,
    ];
    pub const ZOO_ICONS: [Self; 13] = [
        Self::Africa,
        Self::Americas,
        Self::Asia,
        Self::Australia,
        Self::Europe,
        Self::Bird,
        Self::Herbivore,
        Self::Predator,
        Self::Primate,
        Self::Reptile,
        Self::Bear,
        Self::Pet,
        Self::SeaAnimal,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Africa => "africa",
            Self::Americas => "americas",
            Self::Asia => "asia",
            Self::Australia => "australia",
            Self::Europe => "europe",
            Self::Bear => "bear",
            Self::Bird => "bird",
            Self::Herbivore => "herbivore",
            Self::Pet => "pet",
            Self::Predator => "predator",
            Self::Primate => "primate",
            Self::Reptile => "reptile",
            Self::Rock => "rock",
            Self::Science => "science",
            Self::Water => "water",
            Self::SeaAnimal => "sea_animal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "africa" => Some(Self::Africa),
            "americas" => Some(Self::Americas),
            "asia" => Some(Self::Asia),
            "australia" => Some(Self::Australia),
            "europe" => Some(Self::Europe),
            "bear" => Some(Self::Bear),
            "bird" => Some(Self::Bird),
            "herbivore" => Some(Self::Herbivore),
            "pet" | "petting" => Some(Self::Pet),
            "predator" => Some(Self::Predator),
            "primate" => Some(Self::Primate),
            "reptile" => Some(Self::Reptile),
            "rock" => Some(Self::Rock),
            "science" | "research" => Some(Self::Science),
            "water" => Some(Self::Water),
            "sea_animal" => Some(Self::SeaAnimal),
            _ => None,
        }
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum Continent {
    Africa = 0,
    Americas = 1,
    Asia = 2,
    Australia = 3,
    Europe = 4,
}

impl Continent {
    pub const ALL: [Self; 5] = [
        Self::Africa,
        Self::Americas,
        Self::Asia,
        Self::Australia,
        Self::Europe,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Africa => "africa",
            Self::Americas => "americas",
            Self::Asia => "asia",
            Self::Australia => "australia",
            Self::Europe => "europe",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "africa" => Some(Self::Africa),
            "americas" => Some(Self::Americas),
            "asia" => Some(Self::Asia),
            "australia" => Some(Self::Australia),
            "europe" => Some(Self::Europe),
            _ => None,
        }
    }

    pub const fn to_icon(self) -> Icon {
        match self {
            Self::Africa => Icon::Africa,
            Self::Americas => Icon::Americas,
            Self::Asia => Icon::Asia,
            Self::Australia => Icon::Australia,
            Self::Europe => Icon::Europe,
        }
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum University {
    Hand = 0,
    Science2 = 1,
    ScienceRep = 2,
    AnimalBird = 3,
    AnimalPredator = 4,
    AnimalPrimate = 5,
    AnimalHerbivore = 6,
    AnimalReptile = 7,
    AnimalSeaAnimal = 8,
}

impl University {
    pub const BASE: [Self; 3] = [Self::Hand, Self::Science2, Self::ScienceRep];
    pub const ANIMAL: [Self; 6] = [
        Self::AnimalBird,
        Self::AnimalPredator,
        Self::AnimalPrimate,
        Self::AnimalHerbivore,
        Self::AnimalReptile,
        Self::AnimalSeaAnimal,
    ];
    pub const ALL_MARINE: [Self; 9] = [
        Self::Hand,
        Self::Science2,
        Self::ScienceRep,
        Self::AnimalBird,
        Self::AnimalPredator,
        Self::AnimalPrimate,
        Self::AnimalHerbivore,
        Self::AnimalReptile,
        Self::AnimalSeaAnimal,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hand => "hand",
            Self::Science2 => "science2",
            Self::ScienceRep => "science_rep",
            Self::AnimalBird => "animal:bird",
            Self::AnimalPredator => "animal:predator",
            Self::AnimalPrimate => "animal:primate",
            Self::AnimalHerbivore => "animal:herbivore",
            Self::AnimalReptile => "animal:reptile",
            Self::AnimalSeaAnimal => "animal:sea_animal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "hand" => Some(Self::Hand),
            "science2" => Some(Self::Science2),
            "science_rep" => Some(Self::ScienceRep),
            "animal:bird" => Some(Self::AnimalBird),
            "animal:predator" => Some(Self::AnimalPredator),
            "animal:primate" => Some(Self::AnimalPrimate),
            "animal:herbivore" => Some(Self::AnimalHerbivore),
            "animal:reptile" => Some(Self::AnimalReptile),
            "animal:sea_animal" => Some(Self::AnimalSeaAnimal),
            _ => None,
        }
    }

    pub const fn is_animal(self) -> bool {
        (self as u8) >= 3
    }

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    pub const fn animal_icon(self) -> Option<Icon> {
        match self {
            Self::AnimalBird => Some(Icon::Bird),
            Self::AnimalPredator => Some(Icon::Predator),
            Self::AnimalPrimate => Some(Icon::Primate),
            Self::AnimalHerbivore => Some(Icon::Herbivore),
            Self::AnimalReptile => Some(Icon::Reptile),
            Self::AnimalSeaAnimal => Some(Icon::SeaAnimal),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum BonusTile {
    Money10 = 0,
    Xtoken3 = 1,
    Reputation2 = 2,
    University = 3,
    PartnerZoo = 4,
    Enclosure3 = 5,
    Cards3 = 6,
    Multiplier = 7,
    Sponsor = 8,
    IgnoreAnimalRequirements3 = 9,
    BaseProjectRequirementIcon1 = 10,
    ExtraShift1 = 11,
    Posturing3 = 12,
    Adaptation3 = 13,
    SnapAndHandLimit1 = 14,
}

impl BonusTile {
    /// Sorted lexicographically to match `sorted((*T.BONUS_TILES, *T.MARINE_BONUS_TILES))` in `engine.py:96`.
    pub const ALL_MARINE_SORTED: [Self; 15] = [
        Self::Adaptation3,
        Self::BaseProjectRequirementIcon1,
        Self::Cards3,
        Self::Enclosure3,
        Self::ExtraShift1,
        Self::IgnoreAnimalRequirements3,
        Self::Money10,
        Self::Multiplier,
        Self::PartnerZoo,
        Self::Posturing3,
        Self::Reputation2,
        Self::SnapAndHandLimit1,
        Self::Sponsor,
        Self::University,
        Self::Xtoken3,
    ];

    /// Lexicographically sorted 9 base-game bonus tiles (`sorted(T.BONUS_TILES)`).
    pub const ALL_BASE_SORTED: [Self; 9] = [
        Self::Cards3,
        Self::Enclosure3,
        Self::Money10,
        Self::Multiplier,
        Self::PartnerZoo,
        Self::Reputation2,
        Self::Sponsor,
        Self::University,
        Self::Xtoken3,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Money10 => "money10",
            Self::Xtoken3 => "xtoken3",
            Self::Reputation2 => "reputation2",
            Self::University => "university",
            Self::PartnerZoo => "partner_zoo",
            Self::Enclosure3 => "enclosure3",
            Self::Cards3 => "cards3",
            Self::Multiplier => "multiplier",
            Self::Sponsor => "sponsor",
            Self::IgnoreAnimalRequirements3 => "ignore_animal_requirements_3",
            Self::BaseProjectRequirementIcon1 => "base_project_requirement_icon_1",
            Self::ExtraShift1 => "extra_shift_1",
            Self::Posturing3 => "posturing_3",
            Self::Adaptation3 => "adaptation_3",
            Self::SnapAndHandLimit1 => "snap_and_hand_limit_1",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "money10" => Some(Self::Money10),
            "xtoken3" => Some(Self::Xtoken3),
            "reputation2" => Some(Self::Reputation2),
            "university" => Some(Self::University),
            "partner_zoo" => Some(Self::PartnerZoo),
            "enclosure3" => Some(Self::Enclosure3),
            "cards3" => Some(Self::Cards3),
            "multiplier" => Some(Self::Multiplier),
            "sponsor" => Some(Self::Sponsor),
            "ignore_animal_requirements_3" => Some(Self::IgnoreAnimalRequirements3),
            "base_project_requirement_icon_1" => Some(Self::BaseProjectRequirementIcon1),
            "extra_shift_1" => Some(Self::ExtraShift1),
            "posturing_3" => Some(Self::Posturing3),
            "adaptation_3" => Some(Self::Adaptation3),
            "snap_and_hand_limit_1" => Some(Self::SnapAndHandLimit1),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_held(self) -> bool {
        matches!(
            self,
            Self::Sponsor
                | Self::IgnoreAnimalRequirements3
                | Self::BaseProjectRequirementIcon1
                | Self::ExtraShift1
        )
    }

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Terrain {
    Plain = 0,
    Water = 1,
    Rock = 2,
}

/// 10 supported Marine Worlds maps (`0 / A / 1a–8a`).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum MapId {
    #[default]
    Map0 = 0,
    PlanA = 1,
    Plan1a = 2,
    Plan2a = 3,
    Plan3a = 4,
    Plan4a = 5,
    Plan5a = 6,
    Plan6a = 7,
    Plan7a = 8,
    Plan8a = 9,
    Plan1 = 10,
    Plan2 = 11,
    Plan3 = 12,
    Plan4 = 13,
    Plan5 = 14,
    Plan6 = 15,
    Plan7 = 16,
    Plan8 = 17,
    Plant1 = 18,
    Plan9 = 19,
    Plan10 = 20,
    Plan11 = 21,
    Plan12 = 22,
    Plan13 = 23,
    Plan14 = 24,
}

impl MapId {
    pub const COUNT: usize = 25;
    pub const FAMILY_COUNT: usize = 17;
    pub const ALL_10: [Self; 10] = [
        Self::Map0,
        Self::PlanA,
        Self::Plan1a,
        Self::Plan2a,
        Self::Plan3a,
        Self::Plan4a,
        Self::Plan5a,
        Self::Plan6a,
        Self::Plan7a,
        Self::Plan8a,
    ];
    pub const ORIG_8: [Self; 8] = [
        Self::Plan1,
        Self::Plan2,
        Self::Plan3,
        Self::Plan4,
        Self::Plan5,
        Self::Plan6,
        Self::Plan7,
        Self::Plan8,
    ];
    pub const EXP_7: [Self; 7] = [
        Self::Plant1,
        Self::Plan9,
        Self::Plan10,
        Self::Plan11,
        Self::Plan12,
        Self::Plan13,
        Self::Plan14,
    ];
    pub const ALL_18: [Self; 18] = [
        Self::Map0,
        Self::PlanA,
        Self::Plan1a,
        Self::Plan2a,
        Self::Plan3a,
        Self::Plan4a,
        Self::Plan5a,
        Self::Plan6a,
        Self::Plan7a,
        Self::Plan8a,
        Self::Plan1,
        Self::Plan2,
        Self::Plan3,
        Self::Plan4,
        Self::Plan5,
        Self::Plan6,
        Self::Plan7,
        Self::Plan8,
    ];
    pub const ALL_25: [Self; 25] = [
        Self::Map0,
        Self::PlanA,
        Self::Plan1a,
        Self::Plan2a,
        Self::Plan3a,
        Self::Plan4a,
        Self::Plan5a,
        Self::Plan6a,
        Self::Plan7a,
        Self::Plan8a,
        Self::Plan1,
        Self::Plan2,
        Self::Plan3,
        Self::Plan4,
        Self::Plan5,
        Self::Plan6,
        Self::Plan7,
        Self::Plan8,
        Self::Plant1,
        Self::Plan9,
        Self::Plan10,
        Self::Plan11,
        Self::Plan12,
        Self::Plan13,
        Self::Plan14,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    /// 17-family mechanic group index (0=map0, 1..8=plan1..8/1a..8a, 9=plana, 10=plant1, 11..16=plan9..14).
    #[inline]
    pub const fn family_id(self) -> u8 {
        match self {
            Self::Map0 => 0,
            Self::Plan1 | Self::Plan1a => 1,
            Self::Plan2 | Self::Plan2a => 2,
            Self::Plan3 | Self::Plan3a => 3,
            Self::Plan4 | Self::Plan4a => 4,
            Self::Plan5 | Self::Plan5a => 5,
            Self::Plan6 | Self::Plan6a => 6,
            Self::Plan7 | Self::Plan7a => 7,
            Self::Plan8 | Self::Plan8a => 8,
            Self::PlanA => 9,
            Self::Plant1 => 10,
            Self::Plan9 => 11,
            Self::Plan10 => 12,
            Self::Plan11 => 13,
            Self::Plan12 => 14,
            Self::Plan13 => 15,
            Self::Plan14 => 16,
        }
    }

    /// True for the 10 maps present in Base `tables.MAPS` (`map0, plana, plan1..8`).
    #[inline]
    pub const fn has_base_board(self) -> bool {
        matches!(
            self,
            Self::Map0
                | Self::PlanA
                | Self::Plan1
                | Self::Plan2
                | Self::Plan3
                | Self::Plan4
                | Self::Plan5
                | Self::Plan6
                | Self::Plan7
                | Self::Plan8
        )
    }

    /// True for Marine Worlds alternate A-side maps (`plan1a`..`plan8a`).
    #[inline]
    pub const fn is_alt_side(self) -> bool {
        matches!(
            self,
            Self::Plan1a
                | Self::Plan2a
                | Self::Plan3a
                | Self::Plan4a
                | Self::Plan5a
                | Self::Plan6a
                | Self::Plan7a
                | Self::Plan8a
        )
    }

    /// True if this map belongs to a 1..8 / 1a..8a twin pair.
    #[inline]
    pub const fn has_twin_side(self) -> bool {
        let fid = self.family_id();
        fid >= 1 && fid <= 8
    }

    /// Number of orthogonal cross-map mechanic descriptor bits in `v19`.
    pub const V19_MECHANIC_BITS: usize = 17;

    /// Data-driven 17-bit cross-map shared mechanic multi-hot for `v19` decoupled map features.
    /// Twin maps (`plan1` & `plan1a`, ..., `plan8` & `plan8a`) ALWAYS produce identical mechanic bits!
    /// Bit layout:
    ///   0: has_twin_side (plan1..8, plan1a..8a)
    ///   1: has_prebuilt (plana, plan13 — opening prebuilt enclosure on step 0)
    ///   2: has_harbor_or_sell (plan4, plan4a)
    ///   3: has_outdoor_extra_size (plan2, plan2a)
    ///   4: has_terrain_or_placement_rule (plan1/1a tower, plan3/3a lake, plan5/5a park, plan6/6a ice cream, plan7/7a research, plan8/8a hollywood)
    ///   5: has_full_coverage_bonus (plant1, plan9..14: +7 appeal full cover)
    ///   6: has_paired_development (plant1, plan9..14: dual partner-zoo/uni development)
    ///   7: has_worker_slot_bonus (plan9..14: worker-slot bonus trigger)
    ///   8: has_discard_boost (plant1)
    ///   9: has_scavenging_bonus (plant1)
    ///  10: has_mark_bonus (plant1, plan12, plan13)
    ///  11: has_continent_areas (plan9)
    ///  12: has_rescue_animals (plan10)
    ///  13: has_stored_cards_5upg (plan11)
    ///  14: has_ai_markers (plan12)
    ///  15: has_regions (plan13)
    ///  16: has_lagoon_people_wave_shark (plan14)
    #[inline]
    pub const fn v19_mechanic_bits(self) -> u32 {
        let mut m = 0u32;
        if self.has_twin_side() {
            m |= 1 << 0;
        }
        if matches!(self, Self::PlanA | Self::Plan13) {
            m |= 1 << 1;
        }
        if matches!(self, Self::Plan4 | Self::Plan4a) {
            m |= 1 << 2;
        }
        if matches!(self, Self::Plan2 | Self::Plan2a) {
            m |= 1 << 3;
        }
        if matches!(
            self,
            Self::Plan1
                | Self::Plan1a
                | Self::Plan3
                | Self::Plan3a
                | Self::Plan5
                | Self::Plan5a
                | Self::Plan6
                | Self::Plan6a
                | Self::Plan7
                | Self::Plan7a
                | Self::Plan8
                | Self::Plan8a
        ) {
            m |= 1 << 4;
        }
        if matches!(
            self,
            Self::Plant1
                | Self::Plan9
                | Self::Plan10
                | Self::Plan11
                | Self::Plan12
                | Self::Plan13
                | Self::Plan14
        ) {
            m |= (1 << 5) | (1 << 6);
        }
        if matches!(
            self,
            Self::Plan9
                | Self::Plan10
                | Self::Plan11
                | Self::Plan12
                | Self::Plan13
                | Self::Plan14
        ) {
            m |= 1 << 7;
        }
        if matches!(self, Self::Plant1) {
            m |= (1 << 8) | (1 << 9);
        }
        if matches!(self, Self::Plant1 | Self::Plan12 | Self::Plan13) {
            m |= 1 << 10;
        }
        if matches!(self, Self::Plan9) {
            m |= 1 << 11;
        }
        if matches!(self, Self::Plan10) {
            m |= 1 << 12;
        }
        if matches!(self, Self::Plan11) {
            m |= 1 << 13;
        }
        if matches!(self, Self::Plan12) {
            m |= 1 << 14;
        }
        if matches!(self, Self::Plan13) {
            m |= 1 << 15;
        }
        if matches!(self, Self::Plan14) {
            m |= 1 << 16;
        }
        m
    }

    /// Compute normalized 17-family balanced sampling weights for any `pool`.
    /// Each unique present `family_id()` receives equal total mass `1 / n_families`,
    /// split evenly among its members in `pool`:
    ///   - On `ALL_25`: 9 solo maps get `1/17 = 5.882%` each (`52.94%` total);
    ///     8 twin pairs (`plan1/1a..8/8a`) get `1/17 = 5.882%` per pair (`2.941%` each, `47.06%` total).
    pub fn family_balanced_weights(pool: &[Self]) -> Vec<f32> {
        if pool.is_empty() {
            return Vec::new();
        }
        let mut counts = [0u32; Self::FAMILY_COUNT];
        for &m in pool {
            counts[m.family_id() as usize] += 1;
        }
        let n_families = counts.iter().filter(|&&c| c > 0).count().max(1) as f64;
        pool.iter()
            .map(|&m| {
                let c = counts[m.family_id() as usize].max(1) as f64;
                (1.0 / (n_families * c)) as f32
            })
            .collect()
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Map0 => "map0",
            Self::PlanA => "plana",
            Self::Plan1a => "plan1a",
            Self::Plan2a => "plan2a",
            Self::Plan3a => "plan3a",
            Self::Plan4a => "plan4a",
            Self::Plan5a => "plan5a",
            Self::Plan6a => "plan6a",
            Self::Plan7a => "plan7a",
            Self::Plan8a => "plan8a",
            Self::Plan1 => "plan1",
            Self::Plan2 => "plan2",
            Self::Plan3 => "plan3",
            Self::Plan4 => "plan4",
            Self::Plan5 => "plan5",
            Self::Plan6 => "plan6",
            Self::Plan7 => "plan7",
            Self::Plan8 => "plan8",
            Self::Plant1 => "plant1",
            Self::Plan9 => "plan9",
            Self::Plan10 => "plan10",
            Self::Plan11 => "plan11",
            Self::Plan12 => "plan12",
            Self::Plan13 => "plan13",
            Self::Plan14 => "plan14",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "map0" | "0" => Some(Self::Map0),
            "plana" | "a" => Some(Self::PlanA),
            "plan1a" | "1a" => Some(Self::Plan1a),
            "plan2a" | "2a" => Some(Self::Plan2a),
            "plan3a" | "3a" => Some(Self::Plan3a),
            "plan4a" | "4a" => Some(Self::Plan4a),
            "plan5a" | "5a" => Some(Self::Plan5a),
            "plan6a" | "6a" => Some(Self::Plan6a),
            "plan7a" | "7a" => Some(Self::Plan7a),
            "plan8a" | "8a" => Some(Self::Plan8a),
            "plan1" | "1" => Some(Self::Plan1),
            "plan2" | "2" => Some(Self::Plan2),
            "plan3" | "3" => Some(Self::Plan3),
            "plan4" | "4" => Some(Self::Plan4),
            "plan5" | "5" => Some(Self::Plan5),
            "plan6" | "6" => Some(Self::Plan6),
            "plan7" | "7" => Some(Self::Plan7),
            "plan8" | "8" => Some(Self::Plan8),
            "plant1" | "t1" => Some(Self::Plant1),
            "plan9" | "9" => Some(Self::Plan9),
            "plan10" | "10" => Some(Self::Plan10),
            "plan11" | "11" => Some(Self::Plan11),
            "plan12" | "12" => Some(Self::Plan12),
            "plan13" | "13" => Some(Self::Plan13),
            "plan14" | "14" => Some(Self::Plan14),
            _ => None,
        }
    }

    /// Exact `encode.board_id(map_name, marine=True)` index in frozen Python Oracle.
    #[inline]
    pub const fn oracle_board_id(self) -> i16 {
        26 + self.oracle_onehot_idx() as i16
    }

    #[inline]
    pub const fn oracle_board_id_for(self, marine: bool) -> i16 {
        (if marine { 26 } else { 1 }) + self.oracle_onehot_idx() as i16
    }

    /// Exact index in `encode.MARINE_MAP_NAMES` (length 25) for scalar one-hot.
    #[inline]
    pub const fn oracle_onehot_idx(self) -> usize {
        match self {
            Self::Map0 => 0,
            Self::Plan1 => 1,
            Self::Plan2 => 2,
            Self::Plan3 => 3,
            Self::Plan4 => 4,
            Self::Plan5 => 5,
            Self::Plan6 => 6,
            Self::Plan7 => 7,
            Self::Plan8 => 8,
            Self::PlanA => 9,
            Self::Plan1a => 10,
            Self::Plan2a => 11,
            Self::Plan3a => 12,
            Self::Plan4a => 13,
            Self::Plan5a => 14,
            Self::Plan6a => 15,
            Self::Plan7a => 16,
            Self::Plan8a => 17,
            Self::Plant1 => 18,
            Self::Plan9 => 19,
            Self::Plan10 => 20,
            Self::Plan11 => 21,
            Self::Plan12 => 22,
            Self::Plan13 => 23,
            Self::Plan14 => 24,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ContinentReward {
    Reputation1 = 0,
    Money4 = 1,
    Appeal2 = 2,
    Clever1 = 3,
    FreeKioskOrPavilion = 4,
}

impl ContinentReward {
    pub const ALL: [Self; 5] = [
        Self::Reputation1,
        Self::Money4,
        Self::Appeal2,
        Self::Clever1,
        Self::FreeKioskOrPavilion,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reputation1 => "reputation_1",
            Self::Money4 => "money_4",
            Self::Appeal2 => "appeal_2",
            Self::Clever1 => "clever_1",
            Self::FreeKioskOrPavilion => "free_kiosk_or_pavilion",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RegionId {
    North = 0,
    East = 1,
    South = 2,
    West = 3,
}

impl RegionId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::North => "north",
            Self::East => "east",
            Self::South => "south",
            Self::West => "west",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "north" => Some(Self::North),
            "east" => Some(Self::East),
            "south" => Some(Self::South),
            "west" => Some(Self::West),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PlacementBonus {
    Money5 = 0,
    Money10 = 1,
    Xtoken = 2,
    Rep2 = 3,
    Card = 4,
    Clever = 5,
    Money2 = 6,
    Rep1 = 7,
    Worker1 = 8,
    PartnerZoo = 9,
    University = 10,
    Multiplier = 11,
    Kiosk = 12,
    SponsorForMoney = 13,
    Mark = 14,
    Scavenging = 15,
    Store = 16,
    ExtraShift = 17,
    Adapt = 18,
    Appeal1 = 19,
    Shark = 20,
    Wave = 21,
    RescueDigging = 22,
}

impl PlacementBonus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Money5 => "money5",
            Self::Money10 => "money10",
            Self::Xtoken => "xtoken",
            Self::Rep2 => "rep2",
            Self::Card => "card",
            Self::Clever => "clever",
            Self::Money2 => "money2",
            Self::Rep1 => "rep1",
            Self::Worker1 => "worker1",
            Self::PartnerZoo => "partner_zoo",
            Self::University => "university",
            Self::Multiplier => "multiplier",
            Self::Kiosk => "kiosk",
            Self::SponsorForMoney => "sponsor_for_money",
            Self::Mark => "mark",
            Self::Scavenging => "scavenging",
            Self::Store => "store",
            Self::ExtraShift => "extra_shift",
            Self::Adapt => "adapt",
            Self::Appeal1 => "appeal1",
            Self::Shark => "shark",
            Self::Wave => "wave",
            Self::RescueDigging => "rescue_digging",
        }
    }

    pub fn from_marine_key(s: &str) -> Option<Self> {
        match s {
            "money_5" | "money5" => Some(Self::Money5),
            "money_10" | "money10" => Some(Self::Money10),
            "money_2" | "money2" => Some(Self::Money2),
            "x_1" | "xtoken" => Some(Self::Xtoken),
            "reputation_1" | "rep1" => Some(Self::Rep1),
            "reputation_2" | "rep2" => Some(Self::Rep2),
            "take_card_1" | "card" => Some(Self::Card),
            "clever_1" | "clever" => Some(Self::Clever),
            "worker_1" | "worker1" => Some(Self::Worker1),
            "partner_zoo_1" | "partner_zoo" => Some(Self::PartnerZoo),
            "university_1" | "university" => Some(Self::University),
            "multiplier_1" | "multiplier" => Some(Self::Multiplier),
            "free_kiosk_1" | "kiosk" => Some(Self::Kiosk),
            "marketing_1" | "paid_sponsor_by_level" | "sponsor_for_money" => {
                Some(Self::SponsorForMoney)
            }
            "mark_1" | "marking_1" | "mark" => Some(Self::Mark),
            "scavenging_3" | "scavenging" => Some(Self::Scavenging),
            "store_1" | "store" => Some(Self::Store),
            "extra_shift_1" | "extra_shift" => Some(Self::ExtraShift),
            "adapt_1" | "adapt" => Some(Self::Adapt),
            "appeal_1" | "appeal1" => Some(Self::Appeal1),
            "shark_attack_1" | "shark" => Some(Self::Shark),
            "wave_1" | "wave" => Some(Self::Wave),
            "rescue_digging_1" | "rescue_digging" => Some(Self::RescueDigging),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum BuildingKind {
    Enclosure = 0,
    Kiosk = 1,
    Pavilion = 2,
    PettingZoo = 3,
    ReptileHouse = 4,
    Aviary = 5,
    SmallAquarium = 6,
    LargeAquarium = 7,
    Unique = 8,
    Tunnel = 9,
    Removed = 10,
}

impl BuildingKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enclosure => "enclosure",
            Self::Kiosk => "kiosk",
            Self::Pavilion => "pavilion",
            Self::PettingZoo => "petting_zoo",
            Self::ReptileHouse => "reptile_house",
            Self::Aviary => "aviary",
            Self::SmallAquarium => "small_aquarium",
            Self::LargeAquarium => "large_aquarium",
            Self::Unique => "unique",
            Self::Tunnel => "tunnel",
            Self::Removed => "removed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "enclosure" => Some(Self::Enclosure),
            "kiosk" => Some(Self::Kiosk),
            "pavilion" => Some(Self::Pavilion),
            "petting_zoo" => Some(Self::PettingZoo),
            "reptile_house" => Some(Self::ReptileHouse),
            "aviary" => Some(Self::Aviary),
            "small_aquarium" => Some(Self::SmallAquarium),
            "large_aquarium" => Some(Self::LargeAquarium),
            "unique" => Some(Self::Unique),
            "tunnel" => Some(Self::Tunnel),
            "removed" => Some(Self::Removed),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_special(self) -> bool {
        matches!(
            self,
            Self::PettingZoo
                | Self::ReptileHouse
                | Self::Aviary
                | Self::SmallAquarium
                | Self::LargeAquarium
        )
    }

    #[inline]
    pub const fn is_aquarium(self) -> bool {
        matches!(self, Self::SmallAquarium | Self::LargeAquarium)
    }

    #[inline]
    pub const fn is_engineer_kind(self) -> bool {
        matches!(self, Self::Kiosk | Self::Pavilion | Self::Enclosure)
    }

    #[inline]
    pub const fn tank_limit(self) -> Option<u8> {
        match self {
            Self::SmallAquarium => Some(2),
            Self::LargeAquarium => Some(5),
            Self::Tunnel => Some(2),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TokenKind {
    Venom = 0,
    Constriction = 1,
    Multiplier = 2,
}

impl TokenKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Venom => "venom",
            Self::Constriction => "constriction",
            Self::Multiplier => "multiplier",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CardType {
    Animal = 0,
    Sponsor = 1,
    Project = 2,
    Endgame = 3,
}

impl CardType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Animal => "animal",
            Self::Sponsor => "sponsor",
            Self::Project => "project",
            Self::Endgame => "endgame",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ProjectCategory {
    Base = 0,
    Release = 1,
    Breed = 2,
    Normal = 3,
    Management = 4,
}
