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
pub const N_PLAYERS: usize = 2;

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
}

impl MapId {
    pub const COUNT: usize = 10;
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

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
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
            _ => None,
        }
    }

    /// Exact `encode.board_id(map_name, marine=True)` index in frozen Python Oracle.
    #[inline]
    pub const fn oracle_board_id(self) -> i16 {
        match self {
            Self::Map0 => 26,
            Self::PlanA => 35,
            Self::Plan1a => 36,
            Self::Plan2a => 37,
            Self::Plan3a => 38,
            Self::Plan4a => 39,
            Self::Plan5a => 40,
            Self::Plan6a => 41,
            Self::Plan7a => 42,
            Self::Plan8a => 43,
        }
    }

    /// Exact index in `encode.MARINE_MAP_NAMES` (length 25) for scalar one-hot.
    #[inline]
    pub const fn oracle_onehot_idx(self) -> usize {
        match self {
            Self::Map0 => 0,
            Self::PlanA => 9,
            Self::Plan1a => 10,
            Self::Plan2a => 11,
            Self::Plan3a => 12,
            Self::Plan4a => 13,
            Self::Plan5a => 14,
            Self::Plan6a => 15,
            Self::Plan7a => 16,
            Self::Plan8a => 17,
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
            "marketing_1" | "sponsor_for_money" => Some(Self::SponsorForMoney),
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
