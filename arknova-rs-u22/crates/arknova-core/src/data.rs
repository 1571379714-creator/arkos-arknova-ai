//! Static read-only card & map0 data loaded once from the frozen Python Oracle `data/*.json`.
//! Never hand-transcribes card values: directly parses `marine-opening.json`, `marine-maps.json`,
//! and `cards.json` (for exact v17 `CARD_IDS` ordering + Promo #281/#282) + Promo #561.

use crate::hex::{precompute_shape_positions, shape_key_coords, Map0BitTables, ShapePositions};
use crate::ids::{
    ActionKind, BuildingKind, CardId, CardType, CellId, Continent, Icon, MapId, PlacementBonus,
    ProjectCategory, RegionId, ResourceKind, Terrain, N_CARDS, N_CELLS,
};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const DEFAULT_DATA_DIR: &str =
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-universal-audit-20261230/data";

/// Person sponsor card IDs in Marine Worlds + Promo #282 (from `marine_sponsors.py` & `promo.py`).
const PERSON_SPONSOR_STRS: &[&str] = &[
    "202", "203", "210", "211", "212", "213", "214", "216", "217", "219", "221", "229", "230",
    "236", "237", "238", "239", "240", "241", "242", "262", "266", "275", "276", "282",
];

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnimalAbility {
    Action(ActionKind),
    Adapt(u8),
    Appeal(i32),
    Assertion,
    Boost(ActionKind),
    Camouflage,
    Clever,
    Conservation(i32),
    Constriction,
    CutDown,
    Determination,
    Digging(i32),
    Dominance,
    ExtraShift,
    FlockAnimal(u8),
    FullThroated,
    Glide(u8),
    Hunter(u8),
    Hypnosis(u8),
    IconicAnimal(Icon),
    Inventive(i32),
    InventiveBear,
    InventivePrimary,
    Jumping(i32),
    Mark,
    Marketing,
    Money(i32),
    MonkeyGang,
    Multiplier(ActionKind),
    Pack,
    Peacocking,
    Perception4,
    PettingZooAnimal,
    Pilfering1,
    Pilfering2,
    Posturing(i32),
    Pouch(u8),
    Reputation(i32),
    Resistance,
    Scavenging(u8),
    ScubaDive,
    SeaAnimalMagnet,
    SharkAttack(u8),
    Snapping(u8),
    SponsorMagnet,
    Sprint(u8),
    SunBathing(i32),
    Symbiosis,
    TakeCardInRange,
    Trade,
    Venom(u8),
    WaterAffinity(i32),
}

impl AnimalAbility {
    #[inline]
    pub const fn is_after_action(self) -> bool {
        matches!(
            self,
            Self::Mark | Self::Clever | Self::Determination | Self::Boost(_) | Self::Action(_)
        )
    }

    pub fn parse(kind: &str, val: Option<&Value>) -> Result<Self, String> {
        let int_v = || val.and_then(Value::as_i64).unwrap_or(0) as i32;
        let u8_v = || val.and_then(Value::as_u64).unwrap_or(0) as u8;
        match kind {
            "action_association" => Ok(Self::Action(ActionKind::Association)),
            "action_building" => Ok(Self::Action(ActionKind::Build)),
            "action_cards" => Ok(Self::Action(ActionKind::Cards)),
            "action_sponsors" => Ok(Self::Action(ActionKind::Sponsors)),
            "adapt" => Ok(Self::Adapt(u8_v())),
            "appeal" => Ok(Self::Appeal(int_v())),
            "assertion" => Ok(Self::Assertion),
            "boost_animal" => Ok(Self::Boost(ActionKind::Animals)),
            "boost_association" => Ok(Self::Boost(ActionKind::Association)),
            "boost_building" => Ok(Self::Boost(ActionKind::Build)),
            "boost_card" => Ok(Self::Boost(ActionKind::Cards)),
            "boost_sponsors" => Ok(Self::Boost(ActionKind::Sponsors)),
            "camouflage" => Ok(Self::Camouflage),
            "clever" => Ok(Self::Clever),
            "conservation" | "conservation_point" => Ok(Self::Conservation(int_v())),
            "constriction" => Ok(Self::Constriction),
            "cut_down" => Ok(Self::CutDown),
            "determination" => Ok(Self::Determination),
            "digging" => Ok(Self::Digging(int_v())),
            "dominance" => Ok(Self::Dominance),
            "extra_shift" => Ok(Self::ExtraShift),
            "flock_animal" => Ok(Self::FlockAnimal(u8_v())),
            "full_throated" => Ok(Self::FullThroated),
            "glide" => Ok(Self::Glide(u8_v())),
            "hunter" => Ok(Self::Hunter(u8_v())),
            "hypnosis" => Ok(Self::Hypnosis(u8_v())),
            "iconic_animal" => {
                let s = val
                    .and_then(Value::as_str)
                    .ok_or("iconic_animal missing str value")?;
                let ic = Icon::parse(s).ok_or_else(|| format!("bad iconic_animal icon {s}"))?;
                Ok(Self::IconicAnimal(ic))
            }
            "inventive" => Ok(Self::Inventive({ let v = int_v(); if v > 0 { v } else { 1 } })),
            "inventive_bear" => Ok(Self::InventiveBear),
            "inventive_primary" => Ok(Self::InventivePrimary),
            "jumping" => Ok(Self::Jumping(int_v())),
            "mark" => Ok(Self::Mark),
            "marketing" => Ok(Self::Marketing),
            "money" | "reef_money" => Ok(Self::Money(int_v())),
            "monkey_gang" => Ok(Self::MonkeyGang),
            "multiplier_association" => Ok(Self::Multiplier(ActionKind::Association)),
            "multiplier_building" => Ok(Self::Multiplier(ActionKind::Build)),
            "multiplier_card" => Ok(Self::Multiplier(ActionKind::Cards)),
            "multiplier_sponsors" => Ok(Self::Multiplier(ActionKind::Sponsors)),
            "pack" => Ok(Self::Pack),
            "peacocking" => Ok(Self::Peacocking),
            "perception_4" => Ok(Self::Perception4),
            "petting_zoo_animal" => Ok(Self::PettingZooAnimal),
            "pilfering_1" => Ok(Self::Pilfering1),
            "pilfering_2" => Ok(Self::Pilfering2),
            "posturing" => Ok(Self::Posturing(int_v())),
            "pouch" => Ok(Self::Pouch(u8_v())),
            "reputation" => Ok(Self::Reputation(int_v())),
            "resistance" => Ok(Self::Resistance),
            "scavenging" => Ok(Self::Scavenging(u8_v())),
            "scuba_dive" => Ok(Self::ScubaDive),
            "sea_animal_magnet" => Ok(Self::SeaAnimalMagnet),
            "shark_attack" => Ok(Self::SharkAttack(u8_v())),
            "snapping_1" => Ok(Self::Snapping(1)),
            "snapping_2" => Ok(Self::Snapping(2)),
            "sponsor_magnet" => Ok(Self::SponsorMagnet),
            "sprint" => Ok(Self::Sprint(u8_v())),
            "sun_bathing" => Ok(Self::SunBathing(int_v())),
            "symbiosis" => Ok(Self::Symbiosis),
            "take_card_in_range" => Ok(Self::TakeCardInRange),
            "trade" => Ok(Self::Trade),
            "venom" => Ok(Self::Venom(u8_v())),
            "water_affinity" => Ok(Self::WaterAffinity(int_v())),
            other => Err(format!("unknown Marine animal/reef ability {other}")),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccommodationKind {
    PettingZoo,
    ReptileHouse,
    Aviary,
    Aquarium,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Accommodation {
    pub kind: AccommodationKind,
    pub capacity: u8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnimalReq {
    Icon(Icon),
    PartnerZoo,
    AnimalsII,
    Reputation3,
    University,
}

impl AnimalReq {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Icon(ic) => ic.as_str(),
            Self::PartnerZoo => "partner_zoo",
            Self::AnimalsII => "animals_ii",
            Self::Reputation3 => "reputation_3",
            Self::University => "university",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SponsorReq {
    IconAtLeast(Icon, u8),
    BuildingAtLeast(BuildingKind, u8),
    PartnerZoosAtLeast(u8),
    ActionUpgraded(ActionKind),
    TrackAtMostAppeal(i32),
    TrackAtLeastReputation(i32),
}

#[derive(Clone, Debug)]
pub struct MarineBuildingSpec {
    pub size: u8,
    pub shape: SmallVec<[(i8, i8); 5]>,
    pub need_rock: u8,
    pub need_water: u8,
    pub base_need_water: u8,
    pub base_needs_adjacency: bool,
    pub min_border: u8,
    pub shape_idx: usize,
    pub is_tunnel: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetricSpec {
    CountIcons {
        tag: Icon,
        minimum: i32,
    },
    DistinctAnimalTags(SmallVec<[Icon; 8]>),
    DistinctContinentTags,
    CountAnimals {
        min_size: u8,
        max_size: u8,
    },
    ExistsAnimalWithMatchingPartner {
        animal_tag: Icon,
    },
    ReleaseAnimal {
        tag: Icon,
    },
    SupportedProjects,
    EmptyBuildableHexes,
    TrackReputation,
    PlayedSponsorCards,
    StrictlyMoreIconsThanRightNeighbor {
        tags: SmallVec<[Icon; 8]>,
        partner_weight: i32,
    },
    MaximumIconsAmongEligibleTags {
        tags: SmallVec<[Icon; 8]>,
        excluded_projects: SmallVec<[CardId; 6]>,
    },
    MinBuildingCounts(SmallVec<[BuildingKind; 2]>),
    DistinctBuildingShapes,
    CountPrintedConditions,
    IndependentBoardObjectives,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectEffectSpec {
    GainConst {
        resource: ResourceKind,
        amount: i32,
    },
    GainFloorDiv {
        resource: ResourceKind,
        metric: MetricSpec,
        divisor: i32,
    },
    RevealUntilIcon(Icon),
    TriggerReefDwellers,
    Posturing(i32),
    SunBathing(i32),
    Digging(i32),
    HunterMetric(MetricSpec),
    Clever,
}

#[derive(Clone, Debug)]
pub struct ProjectSlot {
    pub position: u8,
    pub min_required: i32,
    pub base_min_required: i32,
    pub release_sizes: SmallVec<[u8; 4]>,
    pub rewards: SmallVec<[(ResourceKind, i32); 2]>,
    pub effects: SmallVec<[ProjectEffectSpec; 2]>,
}

#[derive(Clone, Debug)]
pub struct ProjectSpec {
    pub metric: MetricSpec,
    /// Exact string stored in `player.support_history` (`project["metric"].get("tag", "")`).
    pub metric_tag_str: String,
    pub slots: SmallVec<[ProjectSlot; 3]>,
    pub on_publish: SmallVec<[ProjectEffectSpec; 2]>,
    pub base_play_bonus: SmallVec<[(ResourceKind, i32); 1]>,
    pub repeat_with: SmallVec<[CardId; 2]>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BoardObjectiveKind {
    EveryBuildableHexCovered,
    EveryBorderBuildableHexCovered,
    EveryWaterHexAdjacent,
    EveryRockHexAdjacent,
}

#[derive(Clone, Debug)]
pub enum EndgameScoringSpec {
    Threshold(SmallVec<[(i32, i32); 4]>), // (minimum, conservation)
    PerQualifyingTag { conservation_each: i32, cap: i32 },
    SumSatisfied(SmallVec<[(BoardObjectiveKind, i32); 4]>),
}

#[derive(Clone, Debug)]
pub struct EndgameSpec {
    pub metric: MetricSpec,
    pub scoring: EndgameScoringSpec,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MapReward {
    Gain(ResourceKind, i32),
    Snap,
    OptionalBuild(BuildingKind, u8),
    OptionalChooseBuild(BuildingKind, u8, BuildingKind, u8),
    OptionalMoveActionCard(u8),
    OptionalExtraAction,
    OptionalPouch(u8),
    UnlockTournamentDiscardBoost,
    MaskNextActionStrength,
    ReturnAssociationWorker,
    StoreHandCard,
    Adaptation(u8),
    Hunter(u8),
    OptionalRemoveEmptyStandardEnclosure,
    TakeAllDisplayAnimals,
    OptionalPlaySponsor { free_people: bool },
    OptionalRescueDigging,
    RemoveContinentAreaMarker,
    SharkAttack(u8),
    MapWave,
    MarkDisplayAnimal,
    Scavenging(u8),
}

impl MapReward {
    /// Returns `Some((kind, amount))` iff this matches Python `map_program_gains` (`op == "gain"`).
    pub fn pure_gain(self) -> Option<(ResourceKind, i32)> {
        match self {
            Self::Gain(kind, amt)
                if matches!(
                    kind,
                    ResourceKind::Money
                        | ResourceKind::Appeal
                        | ResourceKind::Conservation
                        | ResourceKind::Reputation
                        | ResourceKind::XToken
                ) =>
            {
                Some((kind, amt))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CardDef {
    pub id: CardId,
    /// Numeric ID (e.g. `"281"` -> `281`, `"001"` -> `1`) for O(1) sponsor/card dispatch.
    pub card_num: u16,
    /// Lexicographical rank of `id_str` (0..=299) for O(1) Python `sorted(cards)` ordering.
    pub lex_rank: u16,
    pub id_str: String,
    pub name: String,
    pub card_type: CardType,
    pub cost: i32,
    pub size: u8,
    pub level: i32,
    pub base_game: bool,
    pub appeal: i32,
    pub conservation: i32,
    pub reputation: i32,
    pub base_appeal: i32,
    pub base_conservation: i32,
    pub wave: bool,
    pub reef_dweller: bool,
    pub standard_size: Option<u8>,
    pub enc_rock: u8,
    pub enc_water: u8,
    pub printed_condition_count: u8,
    pub is_small: bool,
    pub is_large: bool,
    pub is_person_sponsor: bool,
    pub tags: SmallVec<[Icon; 4]>,
    pub base_tags: SmallVec<[Icon; 4]>,
    pub printed_icons: [u8; Icon::COUNT],
    pub base_printed_icons: [u8; Icon::COUNT],
    pub accommodations: SmallVec<[Accommodation; 3]>,
    pub animal_reqs: SmallVec<[AnimalReq; 4]>,
    pub sponsor_reqs: SmallVec<[SponsorReq; 3]>,
    pub marine_abilities: SmallVec<[AnimalAbility; 4]>,
    pub marine_abilities_peaceful: SmallVec<[AnimalAbility; 4]>,
    pub reef_abilities: SmallVec<[AnimalAbility; 2]>,
    pub flock_size: Option<u8>,
    pub marine_building: Option<MarineBuildingSpec>,
    pub project_category: Option<ProjectCategory>,
    pub project_icon: Option<Icon>,
    pub project: Option<ProjectSpec>,
    pub endgame: Option<EndgameSpec>,
    /// Raw JSON retained for parity inspection tools.
    pub raw_project: Option<Value>,
    pub raw_endgame_metric: Option<Value>,
    pub raw_endgame_scoring: Option<Value>,
}

impl CardDef {
    #[inline]
    pub fn active_marine_abilities(&self, peaceful: bool) -> &[AnimalAbility] {
        if peaceful {
            &self.marine_abilities_peaceful
        } else {
            &self.marine_abilities
        }
    }

    #[inline]
    pub fn printed_icons_for(&self, is_marine: bool) -> &[u8; Icon::COUNT] {
        if is_marine {
            &self.printed_icons
        } else {
            &self.base_printed_icons
        }
    }

    #[inline]
    pub fn tags_for(&self, is_marine: bool) -> &[Icon] {
        if is_marine {
            &self.tags
        } else {
            &self.base_tags
        }
    }

    #[inline]
    pub fn appeal_for(&self, is_marine: bool) -> i32 {
        if is_marine {
            self.appeal
        } else {
            self.base_appeal
        }
    }

    #[inline]
    pub fn conservation_for(&self, is_marine: bool) -> i32 {
        if is_marine {
            self.conservation
        } else {
            self.base_conservation
        }
    }

    fn empty() -> Self {
        Self {
            id: CardId::NONE,
            card_num: 0,
            lex_rank: 0,
            id_str: String::new(),
            name: String::new(),
            card_type: CardType::Animal,
            cost: 0,
            size: 0,
            level: 0,
            base_game: false,
            appeal: 0,
            conservation: 0,
            reputation: 0,
            base_appeal: 0,
            base_conservation: 0,
            wave: false,
            reef_dweller: false,
            standard_size: None,
            enc_rock: 0,
            enc_water: 0,
            printed_condition_count: 0,
            is_small: false,
            is_large: false,
            is_person_sponsor: false,
            tags: SmallVec::new(),
            base_tags: SmallVec::new(),
            printed_icons: [0; Icon::COUNT],
            base_printed_icons: [0; Icon::COUNT],
            accommodations: SmallVec::new(),
            animal_reqs: SmallVec::new(),
            sponsor_reqs: SmallVec::new(),
            marine_abilities: SmallVec::new(),
            marine_abilities_peaceful: SmallVec::new(),
            reef_abilities: SmallVec::new(),
            flock_size: None,
            marine_building: None,
            project_category: None,
            project_icon: None,
            project: None,
            endgame: None,
            raw_project: None,
            raw_endgame_metric: None,
            raw_endgame_scoring: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Map0Cell {
    pub id: CellId,
    pub q: i8,
    pub r: i8,
    pub terrain: Terrain,
    pub bonus: Option<PlacementBonus>,
    pub build2_only: bool,
}

pub type MapRewardList = SmallVec<[MapReward; 2]>;
pub type MapTokenPair = (MapRewardList, MapRewardList);

#[derive(Clone, Debug)]
pub struct PairedDevReward {
    pub ordinal: u8,
    pub req_pz: u8,
    pub req_uni: u8,
    pub effects: MapRewardList,
}

#[derive(Clone, Debug)]
pub struct RegionDef {
    pub id: RegionId,
    pub cells_mask: u64,
    pub immediate: MapRewardList,
    pub income: MapRewardList,
}

#[derive(Clone, Debug)]
pub struct Map0Def {
    pub cells: [Map0Cell; N_CELLS],
    pub bits: Map0BitTables,
    /// Precomputed standard + special Marine shapes (`[0..12]`):
    /// 0..5 = Enc1..Enc5, 5 = Kiosk, 6 = Pavilion, 7 = PettingZoo,
    /// 8 = ReptileHouse, 9 = Aviary, 10 = SmallAquarium, 11 = LargeAquarium.
    pub std_shapes: Vec<ShapePositions>,
    /// Precomputed Base-game standard/special shapes (`hexmap.SHAPES`, `reflect=false`).
    pub base_std_shapes: Vec<ShapePositions>,
    /// Precomputed sponsor unique building shapes (indexed by `MarineBuildingSpec::shape_idx`).
    pub sponsor_shapes: Vec<ShapePositions>,
    /// Precomputed Base-game sponsor unique building shapes (`reflect=false`).
    pub base_sponsor_shapes: Vec<ShapePositions>,
    /// Base-game `tables.MAPS` tokens `(immediate_rewards, repeats_every_break)` for the 10 Base boards.
    pub base_tokens: [(MapRewardList, bool); 7],
    /// Base-game prebuilt buildings (differs from Marine only on `plana` order: Kiosk first, Enclosure3 second).
    pub base_prebuilt: SmallVec<[(BuildingKind, u8, u64); 2]>,
    /// Canonical shape keys for Marine enclosures of size 2..=5 (indexed by `size - 2`), used by #269 expand.
    pub enclosure_shape_keys: [SmallVec<[(i8, i8); 5]>; 4],
    /// Parsed typed rewards for map0 tokens (immediate, break_income).
    pub tokens: [MapTokenPair; 7],
    pub partner_zoo_slots: [MapRewardList; 4],
    pub university_slots: [MapRewardList; 3],
    pub last_worker: MapRewardList,
    /// Raw JSON programs retained for parity inspection tools.
    pub raw_tokens: Value,
    pub raw_partner_zoo_slots: Value,
    pub raw_university_slots: Value,
    pub raw_last_worker: Value,
    pub map_id: MapId,
    /// Prebuilt buildings placed at game start without triggering bonuses (`plana`).
    pub prebuilt: SmallVec<[(BuildingKind, u8, u64); 2]>,
    /// Map-specific special cell bitmasks (0 when not applicable to this map).
    pub obs_tower_mask: u64,
    pub outdoor_area_mask: u64,
    pub harbor_act_mask: u64,
    pub restaurant_mask: u64,
    pub restaurant_adj_mask: u64,
    pub institute_act_mask: u64,
    pub ice_cream_mask: u64,
    pub hollywood_mask: u64,
    /// Expansion map fields (`plant1`, `plan9`–`plan14`).
    pub worker_slots: Option<[MapRewardList; 5]>,
    pub full_coverage: Option<MapRewardList>,
    pub paired_development: SmallVec<[PairedDevReward; 3]>,
    pub ai_markers_mask: u64,
    pub regions: SmallVec<[RegionDef; 4]>,
    /// Indexed by `Continent::idx()` (`plan9` Geographical Zoo).
    pub continent_areas: [u64; 5],
    pub has_continent_areas: bool,
    pub is_lagoon: bool,
}

impl Map0Def {
    #[inline]
    pub const fn placement_reward(bonus: PlacementBonus) -> MapReward {
        match bonus {
            PlacementBonus::Money5 => MapReward::Gain(ResourceKind::Money, 5),
            PlacementBonus::Money10 => MapReward::Gain(ResourceKind::Money, 10),
            PlacementBonus::Money2 => MapReward::Gain(ResourceKind::Money, 2),
            PlacementBonus::Xtoken => MapReward::Gain(ResourceKind::XToken, 1),
            PlacementBonus::Rep1 => MapReward::Gain(ResourceKind::Reputation, 1),
            PlacementBonus::Rep2 => MapReward::Gain(ResourceKind::Reputation, 2),
            PlacementBonus::Card => MapReward::Gain(ResourceKind::Card, 1),
            PlacementBonus::Clever => MapReward::OptionalMoveActionCard(1),
            PlacementBonus::Worker1 => MapReward::Gain(ResourceKind::Worker, 1),
            PlacementBonus::PartnerZoo => MapReward::Gain(ResourceKind::PartnerZoo, 1),
            PlacementBonus::University => MapReward::Gain(ResourceKind::University, 1),
            PlacementBonus::Multiplier => MapReward::Gain(ResourceKind::Multiplier, 1),
            PlacementBonus::Kiosk => MapReward::OptionalBuild(BuildingKind::Kiosk, 1),
            PlacementBonus::SponsorForMoney => MapReward::Gain(ResourceKind::SponsorForMoney, 1),
            PlacementBonus::Mark => MapReward::MarkDisplayAnimal,
            PlacementBonus::Scavenging => MapReward::Scavenging(3),
            PlacementBonus::Store => MapReward::StoreHandCard,
            PlacementBonus::ExtraShift => MapReward::ReturnAssociationWorker,
            PlacementBonus::Adapt => MapReward::Adaptation(1),
            PlacementBonus::Appeal1 => MapReward::Gain(ResourceKind::Appeal, 1),
            PlacementBonus::Shark => MapReward::SharkAttack(1),
            PlacementBonus::Wave => MapReward::MapWave,
            PlacementBonus::RescueDigging => MapReward::OptionalRescueDigging,
        }
    }
}

/// Named CardId constants resolved once at startup for zero-string special card checks.
#[derive(Copy, Clone, Debug)]
pub struct SpecialCardIds {
    pub c001: CardId,
    pub c108: CardId,
    pub c203: CardId,
    pub c207: CardId,
    pub c208: CardId,
    pub c215: CardId,
    pub c217: CardId,
    pub c218: CardId,
    pub c219: CardId,
    pub c221: CardId,
    pub c224: CardId,
    pub c225: CardId,
    pub c226: CardId,
    pub c227: CardId,
    pub c228: CardId,
    pub c229: CardId,
    pub c230: CardId,
    pub c250: CardId,
    pub c253: CardId,
    pub c261: CardId,
    pub c262: CardId,
    pub c263: CardId,
    pub c265: CardId,
    pub c266: CardId,
    pub c267: CardId,
    pub c268: CardId,
    pub c269: CardId,
    pub c270: CardId,
    pub c271: CardId,
    pub c272: CardId,
    pub c273: CardId,
    pub c274: CardId,
    pub c275: CardId,
    pub c276: CardId,
    pub c278: CardId,
    pub c279: CardId,
    pub c280: CardId,
    pub c281: CardId,
    pub c282: CardId,
    pub c401: CardId,
    pub c561: CardId,
}

#[derive(Clone, Debug)]
pub struct GameData {
    /// Indexed by `CardId::index()` (`0` = dummy empty card, `1..=299` = exact v17 `CARD_IDS`).
    pub cards: Vec<CardDef>,
    pub str_to_id: HashMap<String, CardId>,
    /// Initial sorted card lists matching `engine.py:73-83` (Marine + Promo packs).
    pub initial_marine_deck_base: Vec<CardId>,
    pub initial_promo_deck_cards: Vec<CardId>,
    pub promo_arcade_cards: SmallVec<[CardId; 1]>,
    pub promo_dice_tower_cards: SmallVec<[CardId; 2]>,
    pub initial_final_deck: Vec<CardId>,
    pub initial_base_projects: Vec<CardId>,
    /// Base-game initial sorted decks (`cards.json` where `base_game == true`).
    pub initial_base_deck: Vec<CardId>,
    pub initial_base_final_deck: Vec<CardId>,
    pub initial_base_projects_base: Vec<CardId>,
    /// All 17 `CardType::Endgame` card IDs sorted canonically by `lex_rank` (`"001".."017"`).
    pub final_card_ids: Vec<CardId>,
    /// O(1) lookup table indexed by `CardId::index()` (`0..N_CARDS`): `0..=16` for Endgame cards, `-1` otherwise.
    pub final_card_slot_lut: Vec<i8>,
    /// Precomputed 16-bit canonical belief tag masks indexed by `CardId::index()` (`0..N_CARDS`).
    pub belief_tag_masks: Vec<u16>,
    pub maps: [Map0Def; MapId::COUNT],
    pub special: SpecialCardIds,
}

impl GameData {
    #[inline]
    pub fn map(&self, id: MapId) -> &Map0Def {
        &self.maps[id.idx()]
    }

    /// Map0 reference (useful for coordinate-only lookups since all 10 maps share identical sorted 58 `(q, r)` cells).
    #[inline]
    pub fn map0(&self) -> &Map0Def {
        &self.maps[0]
    }
    #[inline]
    pub fn card(&self, id: CardId) -> &CardDef {
        &self.cards[id.index()]
    }

    #[inline]
    pub fn id_of(&self, s: &str) -> Option<CardId> {
        self.str_to_id.get(s).copied()
    }

    #[inline]
    pub fn id_str(&self, id: CardId) -> &str {
        &self.cards[id.index()].id_str
    }

    #[inline]
    pub fn lex_rank(&self, id: CardId) -> u16 {
        self.cards[id.index()].lex_rank
    }

    /// Canonical `0..17` slot index for an `Endgame` card (sorted by `lex_rank`), or `None`.
    #[inline]
    pub fn final_card_slot(&self, cid: CardId) -> Option<usize> {
        self.final_card_slot_lut
            .get(cid.index())
            .copied()
            .and_then(|s| if s >= 0 { Some(s as usize) } else { None })
    }

    /// Precomputed 16-bit canonical belief tag mask for a card (`0` for `CardId::NONE` and `Endgame`).
    #[inline]
    pub fn card_belief_tag_mask(&self, cid: CardId) -> u16 {
        self.belief_tag_masks.get(cid.index()).copied().unwrap_or(0)
    }

    pub fn std_shape_idx(kind: BuildingKind, size: u8) -> Option<usize> {
        match (kind, size) {
            (BuildingKind::Enclosure, 1) => Some(0),
            (BuildingKind::Enclosure, 2) => Some(1),
            (BuildingKind::Enclosure, 3) => Some(2),
            (BuildingKind::Enclosure, 4) => Some(3),
            (BuildingKind::Enclosure, 5) => Some(4),
            (BuildingKind::Kiosk, 1) => Some(5),
            (BuildingKind::Pavilion, 1) => Some(6),
            (BuildingKind::PettingZoo, 3) => Some(7),
            (BuildingKind::ReptileHouse, 5) => Some(8),
            (BuildingKind::Aviary, 5) => Some(9),
            (BuildingKind::SmallAquarium, 2) => Some(10),
            (BuildingKind::LargeAquarium, 5) => Some(11),
            _ => None,
        }
    }
}

static GLOBAL_DATA: OnceLock<GameData> = OnceLock::new();

pub fn resolve_data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("ARKNOVA_DATA_DIR") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("ARKNOVA_ORACLE_ROOT") {
        return PathBuf::from(p).join("data");
    }
    PathBuf::from(DEFAULT_DATA_DIR)
}

pub fn game_data() -> &'static GameData {
    GLOBAL_DATA.get_or_init(|| {
        let dir = resolve_data_dir();
        load_game_data(&dir).unwrap_or_else(|e| panic!("Failed to load GameData from {dir:?}: {e}"))
    })
}

fn parse_coords_array(val: &Value) -> SmallVec<[(i8, i8); 5]> {
    let mut out = SmallVec::new();
    if let Some(arr) = val.as_array() {
        for item in arr {
            let pair = item.as_array().expect("cell coord pair");
            let q = pair[0].as_i64().expect("q") as i8;
            let r = pair[1].as_i64().expect("r") as i8;
            out.push((q, r));
        }
    }
    out
}

fn parse_map_reward_item(v: &Value) -> Result<MapReward, String> {
    let op = v
        .get("op")
        .and_then(Value::as_str)
        .ok_or("map reward missing op")?;
    let count = v.get("count").and_then(Value::as_i64).unwrap_or(1) as i32;
    match op {
        "gain" => {
            let res = v
                .get("resource")
                .and_then(Value::as_str)
                .ok_or("gain missing resource")?;
            let rk =
                ResourceKind::parse(res).ok_or_else(|| format!("unknown gain resource {res}"))?;
            Ok(MapReward::Gain(rk, count))
        }
        "take_card" => Ok(MapReward::Gain(ResourceKind::Card, count)),
        "hire_worker" => Ok(MapReward::Gain(ResourceKind::Worker, count)),
        "upgrade_action_card" => Ok(MapReward::Gain(ResourceKind::Upgrade, count)),
        "gain_partner_zoo" => Ok(MapReward::Gain(ResourceKind::PartnerZoo, count)),
        "gain_university" => Ok(MapReward::Gain(ResourceKind::University, count)),
        "place_multiplier_token" => Ok(MapReward::Gain(ResourceKind::Multiplier, count)),
        "optional_play_sponsor_for_money" => {
            Ok(MapReward::Gain(ResourceKind::SponsorForMoney, count))
        }
        "snap" => Ok(MapReward::Snap),
        "optional_build" => {
            let def_id = v
                .get("definitionId")
                .and_then(Value::as_str)
                .ok_or("missing definitionId")?;
            let (kind, size) = parse_map_building_def(def_id)?;
            Ok(MapReward::OptionalBuild(kind, size))
        }
        "optional_choose_and_build" => {
            let arr = v
                .get("choices")
                .and_then(Value::as_array)
                .ok_or("optional_choose_and_build missing choices")?;
            if arr.len() != 2 {
                return Err(format!(
                    "expected 2 choices in optional_choose_and_build, got {}",
                    arr.len()
                ));
            }
            let (k0, s0) = parse_map_building_def(arr[0].as_str().ok_or("choice 0 not str")?)?;
            let (k1, s1) = parse_map_building_def(arr[1].as_str().ok_or("choice 1 not str")?)?;
            Ok(MapReward::OptionalChooseBuild(k0, s0, k1, s1))
        }
        "optional_move_action_card" => {
            let rep = v.get("repeat").and_then(Value::as_u64).unwrap_or(1) as u8;
            Ok(MapReward::OptionalMoveActionCard(rep.max(1)))
        }
        "optional_extra_action" => Ok(MapReward::OptionalExtraAction),
        "optional_pouch_hand_cards" => {
            let max_c = v.get("maximum").and_then(Value::as_u64).unwrap_or(1) as u8;
            Ok(MapReward::OptionalPouch(max_c))
        }
        "unlock_map_ability" => Ok(MapReward::UnlockTournamentDiscardBoost),
        "mask_next_action_strength" => Ok(MapReward::MaskNextActionStrength),
        "return_association_worker" => Ok(MapReward::ReturnAssociationWorker),
        "store_hand_card" => Ok(MapReward::StoreHandCard),
        "adaptation" => Ok(MapReward::Adaptation(count as u8)),
        "hunter" => Ok(MapReward::Hunter(count as u8)),
        "optional_remove_empty_standard_enclosure" => {
            Ok(MapReward::OptionalRemoveEmptyStandardEnclosure)
        }
        "take_display_cards" => Ok(MapReward::TakeAllDisplayAnimals),
        "optional_play_sponsor" => {
            let free_people = v
                .get("filter")
                .and_then(|f| f.get("personSponsor"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Ok(MapReward::OptionalPlaySponsor { free_people })
        }
        "optional_digging" => Ok(MapReward::OptionalRescueDigging),
        "remove_continent_area_marker" => Ok(MapReward::RemoveContinentAreaMarker),
        "shark_attack" => Ok(MapReward::SharkAttack(count as u8)),
        "map_wave" => Ok(MapReward::MapWave),
        "choose_unmarked_display_animal" | "mark_display_animal" => Ok(MapReward::MarkDisplayAnimal),
        "shuffle_discard_pile_face_down_and_draw" => Ok(MapReward::Scavenging(count as u8)),
        other => Err(format!("unported map reward op: {other}")),
    }
}

fn parse_map_building_def(def: &str) -> Result<(BuildingKind, u8), String> {
    if let Some(rest) = def.strip_prefix("standard_") {
        let size: u8 = rest
            .parse()
            .map_err(|_| format!("bad standard building {def}"))?;
        return Ok((BuildingKind::Enclosure, size));
    }
    match def {
        "kiosk" => Ok((BuildingKind::Kiosk, 1)),
        "pavilion" => Ok((BuildingKind::Pavilion, 1)),
        "reptile_house" => Ok((BuildingKind::ReptileHouse, 5)),
        "large_bird_aviary" => Ok((BuildingKind::Aviary, 5)),
        other => Err(format!("unknown map building def {other}")),
    }
}

fn parse_map_reward_list(v: &Value) -> Result<MapRewardList, String> {
    let mut out = SmallVec::new();
    if let Some(arr) = v.as_array() {
        for item in arr {
            out.push(parse_map_reward_item(item)?);
        }
    }
    Ok(out)
}

fn parse_metric(v: &Value, str_to_id: &HashMap<String, CardId>) -> Result<MetricSpec, String> {
    let kind = v
        .get("type")
        .and_then(Value::as_str)
        .ok_or("metric missing type")?;
    match kind {
        "count_icons" => {
            let tag_s = v
                .get("tag")
                .and_then(Value::as_str)
                .ok_or("count_icons missing tag")?;
            let tag = Icon::parse(tag_s).ok_or_else(|| format!("bad metric icon {tag_s}"))?;
            let minimum = v.get("minimum").and_then(Value::as_i64).unwrap_or(0) as i32;
            Ok(MetricSpec::CountIcons { tag, minimum })
        }
        "distinct_animal_tags" => {
            let mut inc = SmallVec::new();
            for x in v["include"]
                .as_array()
                .ok_or("distinct_animal_tags missing include")?
            {
                let ts = x.as_str().ok_or("tag not str")?;
                inc.push(Icon::parse(ts).ok_or_else(|| format!("bad icon {ts}"))?);
            }
            Ok(MetricSpec::DistinctAnimalTags(inc))
        }
        "distinct_continent_tags" => Ok(MetricSpec::DistinctContinentTags),
        "count_animals" => {
            let min_size = v
                .get("printedStandardSizeMin")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u8;
            let max_size = v
                .get("printedStandardSizeMax")
                .and_then(Value::as_u64)
                .unwrap_or(99) as u8;
            Ok(MetricSpec::CountAnimals { min_size, max_size })
        }
        "exists_animal_with_matching_partner" => {
            let ts = v
                .get("animalTag")
                .and_then(Value::as_str)
                .ok_or("missing animalTag")?;
            let animal_tag = Icon::parse(ts).ok_or_else(|| format!("bad icon {ts}"))?;
            Ok(MetricSpec::ExistsAnimalWithMatchingPartner { animal_tag })
        }
        "release_animal" => {
            let ts = v
                .get("tag")
                .and_then(Value::as_str)
                .ok_or("release missing tag")?;
            let tag = Icon::parse(ts).ok_or_else(|| format!("bad icon {ts}"))?;
            Ok(MetricSpec::ReleaseAnimal { tag })
        }
        "supported_projects" => Ok(MetricSpec::SupportedProjects),
        "empty_buildable_hexes" => Ok(MetricSpec::EmptyBuildableHexes),
        "track" => {
            let tr = v
                .get("track")
                .and_then(Value::as_str)
                .ok_or("missing track")?;
            if tr != "reputation" {
                return Err(format!("unported track metric {tr}"));
            }
            Ok(MetricSpec::TrackReputation)
        }
        "played_sponsor_cards" => Ok(MetricSpec::PlayedSponsorCards),
        "strictly_more_icons_than_right_neighbor" => {
            let mut tags = SmallVec::new();
            if v.get("tagClass").and_then(Value::as_str) == Some("continent") {
                tags.extend_from_slice(&Icon::CONTINENTS);
            } else {
                for x in v["includedAnimalTags"]
                    .as_array()
                    .ok_or("missing includedAnimalTags")?
                {
                    let ts = x.as_str().ok_or("tag str")?;
                    tags.push(Icon::parse(ts).ok_or_else(|| format!("bad icon {ts}"))?);
                }
            }
            let partner_weight = v
                .get("ownPartnerIconsWeight")
                .and_then(Value::as_i64)
                .unwrap_or(1) as i32;
            Ok(MetricSpec::StrictlyMoreIconsThanRightNeighbor {
                tags,
                partner_weight,
            })
        }
        "maximum_icons_among_eligible_tags" => {
            let mut tags = SmallVec::new();
            if v.get("tagClass").and_then(Value::as_str) == Some("continent") {
                tags.extend_from_slice(&Icon::CONTINENTS);
            } else {
                for x in v["includedAnimalTags"]
                    .as_array()
                    .ok_or("missing includedAnimalTags")?
                {
                    let ts = x.as_str().ok_or("tag str")?;
                    tags.push(Icon::parse(ts).ok_or_else(|| format!("bad icon {ts}"))?);
                }
            }
            let mut excluded_projects = SmallVec::new();
            for x in v["excludedProjectIds"]
                .as_array()
                .ok_or("missing excludedProjectIds")?
            {
                let s = x.as_str().ok_or("excl id str")?;
                excluded_projects.push(
                    *str_to_id
                        .get(s)
                        .ok_or_else(|| format!("unknown excluded project {s}"))?,
                );
            }
            Ok(MetricSpec::MaximumIconsAmongEligibleTags {
                tags,
                excluded_projects,
            })
        }
        "min_building_counts" => {
            let mut kinds = SmallVec::new();
            for x in v["buildingTypes"]
                .as_array()
                .ok_or("missing buildingTypes")?
            {
                let bs = x.as_str().ok_or("bldg str")?;
                kinds.push(BuildingKind::parse(bs).ok_or_else(|| format!("bad bldg {bs}"))?);
            }
            Ok(MetricSpec::MinBuildingCounts(kinds))
        }
        "distinct_building_shapes" => Ok(MetricSpec::DistinctBuildingShapes),
        "count_printed_conditions" => Ok(MetricSpec::CountPrintedConditions),
        "independent_board_objectives" => Ok(MetricSpec::IndependentBoardObjectives),
        other => Err(format!("unported metric type {other}")),
    }
}

fn parse_project_effect(
    v: &Value,
    str_to_id: &HashMap<String, CardId>,
) -> Result<ProjectEffectSpec, String> {
    let kind = v
        .get("type")
        .and_then(Value::as_str)
        .ok_or("proj effect missing type")?;
    match kind {
        "gain" => {
            let res_s = v
                .get("resource")
                .and_then(Value::as_str)
                .ok_or("gain missing resource")?;
            let resource =
                ResourceKind::parse(res_s).ok_or_else(|| format!("bad proj resource {res_s}"))?;
            let amt = &v["amount"];
            if let Some(n) = amt.as_i64() {
                Ok(ProjectEffectSpec::GainConst {
                    resource,
                    amount: n as i32,
                })
            } else if amt.get("type").and_then(Value::as_str) == Some("floor_divide") {
                let metric = parse_metric(&amt["metric"], str_to_id)?;
                let divisor = amt["divisor"].as_i64().ok_or("missing divisor")? as i32;
                Ok(ProjectEffectSpec::GainFloorDiv {
                    resource,
                    metric,
                    divisor,
                })
            } else {
                Err(format!("unsupported project gain amount: {amt}"))
            }
        }
        "reveal_until_icon" => {
            let ts = v
                .get("tag")
                .and_then(Value::as_str)
                .ok_or("reveal missing tag")?;
            let icon = Icon::parse(ts).ok_or_else(|| format!("bad reveal icon {ts}"))?;
            Ok(ProjectEffectSpec::RevealUntilIcon(icon))
        }
        "trigger_reef_dwellers" => Ok(ProjectEffectSpec::TriggerReefDwellers),
        "posturing" => Ok(ProjectEffectSpec::Posturing(
            v.get("amount").and_then(Value::as_i64).unwrap_or(1) as i32,
        )),
        "sun_bathing" => Ok(ProjectEffectSpec::SunBathing(
            v.get("amount").and_then(Value::as_i64).unwrap_or(1) as i32,
        )),
        "digging" => Ok(ProjectEffectSpec::Digging(
            v.get("amount").and_then(Value::as_i64).unwrap_or(1) as i32,
        )),
        "hunter" => {
            let metric = parse_metric(&v["amount"], str_to_id)?;
            Ok(ProjectEffectSpec::HunterMetric(metric))
        }
        "clever" => Ok(ProjectEffectSpec::Clever),
        other => Err(format!("unsupported project effect type {other}")),
    }
}

fn parse_project_spec(
    v: &Value,
    str_to_id: &HashMap<String, CardId>,
) -> Result<ProjectSpec, String> {
    let metric = parse_metric(&v["metric"], str_to_id)?;
    let metric_tag_str = v["metric"]
        .get("tag")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut slots = SmallVec::new();
    for s in v["slots"].as_array().ok_or("project slots not array")? {
        let position = s["position"].as_u64().ok_or("slot position")? as u8;
        let cond = &s["condition"];
        let min_required = cond.get("minimum").and_then(Value::as_i64).unwrap_or(0) as i32;
        let mut release_sizes = SmallVec::new();
        if let Some(vals) = cond.get("values").and_then(Value::as_array) {
            for val in vals {
                release_sizes.push(val.as_u64().ok_or("release size")? as u8);
            }
        }
        let mut rewards = SmallVec::new();
        if let Some(rews) = s.get("rewards").and_then(Value::as_array) {
            for r in rews {
                let rs = r["reward"].as_str().ok_or("slot reward str")?;
                let rk = ResourceKind::parse(rs).ok_or_else(|| format!("bad slot reward {rs}"))?;
                let amt = r["amount"].as_i64().ok_or("slot reward amount")? as i32;
                rewards.push((rk, amt));
            }
        }
        let mut effects = SmallVec::new();
        if let Some(effs) = s.get("effects").and_then(Value::as_array) {
            for e in effs {
                effects.push(parse_project_effect(e, str_to_id)?);
            }
        }
        slots.push(ProjectSlot {
            position,
            min_required,
            base_min_required: min_required,
            release_sizes,
            rewards,
            effects,
        });
    }
    let mut on_publish = SmallVec::new();
    if let Some(pubs) = v.get("on_publish").and_then(Value::as_array) {
        for e in pubs {
            on_publish.push(parse_project_effect(e, str_to_id)?);
        }
    }
    let mut repeat_with = SmallVec::new();
    if let Some(reps) = v.get("repeat_with").and_then(Value::as_array) {
        for r in reps {
            let rs = r.as_str().ok_or("repeat_with str")?;
            repeat_with.push(
                *str_to_id
                    .get(rs)
                    .ok_or_else(|| format!("unknown repeat_with {rs}"))?,
            );
        }
    }
    Ok(ProjectSpec {
        metric,
        metric_tag_str,
        slots,
        on_publish,
        base_play_bonus: SmallVec::new(),
        repeat_with,
    })
}

fn parse_endgame_spec(
    metric_v: &Value,
    scoring_v: &Value,
    str_to_id: &HashMap<String, CardId>,
) -> Result<EndgameSpec, String> {
    let metric = parse_metric(metric_v, str_to_id)?;
    let stype = scoring_v
        .get("type")
        .and_then(Value::as_str)
        .ok_or("scoring missing type")?;
    let scoring = match stype {
        "threshold" => {
            let mut th = SmallVec::new();
            for t in scoring_v["thresholds"]
                .as_array()
                .ok_or("thresholds array")?
            {
                let min_v = t["minimum"].as_i64().ok_or("min")? as i32;
                let cons = t["conservation"].as_i64().ok_or("cons")? as i32;
                th.push((min_v, cons));
            }
            EndgameScoringSpec::Threshold(th)
        }
        "per_qualifying_tag" => EndgameScoringSpec::PerQualifyingTag {
            conservation_each: scoring_v["conservationEach"].as_i64().ok_or("consEach")? as i32,
            cap: scoring_v["cap"].as_i64().ok_or("cap")? as i32,
        },
        "sum_satisfied" => {
            let mut objs = SmallVec::new();
            for o in scoring_v["objectives"]
                .as_array()
                .ok_or("objectives array")?
            {
                let ot = o["type"].as_str().ok_or("obj type")?;
                let kind = match ot {
                    "every_buildable_hex_covered" => BoardObjectiveKind::EveryBuildableHexCovered,
                    "every_border_buildable_hex_covered" => {
                        BoardObjectiveKind::EveryBorderBuildableHexCovered
                    }
                    "every_water_hex_adjacent_to_building" => {
                        BoardObjectiveKind::EveryWaterHexAdjacent
                    }
                    "every_rock_hex_adjacent_to_building" => {
                        BoardObjectiveKind::EveryRockHexAdjacent
                    }
                    other => return Err(format!("unknown board objective {other}")),
                };
                let cons = o["conservation"].as_i64().ok_or("obj cons")? as i32;
                objs.push((kind, cons));
            }
            EndgameScoringSpec::SumSatisfied(objs)
        }
        other => return Err(format!("unknown endgame scoring type {other}")),
    };
    Ok(EndgameSpec { metric, scoring })
}

fn parse_card_entry(
    id: CardId,
    id_str: &str,
    v: &Value,
    map0_bits: &Map0BitTables,
    sponsor_shapes: &mut Vec<ShapePositions>,
    person_set: &HashSet<&str>,
) -> CardDef {
    let mut def = CardDef::empty();
    def.id = id;
    def.card_num = id_str.parse::<u16>().unwrap_or(0);
    def.id_str = id_str.to_string();
    def.name = v
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or(id_str)
        .to_string();

    def.card_type = match v.get("type").and_then(Value::as_str).expect("card type") {
        "animal" => CardType::Animal,
        "sponsor" => CardType::Sponsor,
        "project" => CardType::Project,
        "endgame" => CardType::Endgame,
        other => panic!("unknown card type {other} for {id_str}"),
    };
    def.cost = v.get("cost").and_then(Value::as_i64).unwrap_or(0) as i32;
    def.size = v.get("size").and_then(Value::as_u64).unwrap_or(0) as u8;
    def.level = v.get("level").and_then(Value::as_i64).unwrap_or(0) as i32;
    def.appeal = v.get("appeal").and_then(Value::as_i64).unwrap_or(0) as i32;
    def.conservation = v.get("conservation").and_then(Value::as_i64).unwrap_or(0) as i32;
    def.reputation = v.get("reputation").and_then(Value::as_i64).unwrap_or(0) as i32;
    def.base_appeal = def.appeal;
    def.base_conservation = def.conservation;
    def.wave = v.get("wave").and_then(Value::as_bool).unwrap_or(false);
    def.reef_dweller = v
        .get("reef_dweller")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    def.printed_condition_count = v
        .get("printed_condition_count")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u8;
    def.is_small = def.card_type == CardType::Animal && def.size <= 2;
    def.is_large = def.card_type == CardType::Animal && def.size >= 4;
    def.is_person_sponsor = person_set.contains(id_str);

    // Tags and printed_icons (exact match to `cards.py:122-131`)
    let mut tag_strs: HashSet<&str> = HashSet::new();
    if let Some(tags) = v.get("tags").and_then(Value::as_array) {
        for t in tags {
            if let Some(ts) = t.as_str() {
                tag_strs.insert(ts);
                if let Some(icon) = Icon::parse(ts) {
                    def.tags.push(icon);
                    def.printed_icons[icon.idx()] += 1;
                }
            }
        }
    }
    if let Some(enc) = v.get("enclosure").and_then(Value::as_object) {
        def.standard_size = enc
            .get("standard_size")
            .and_then(Value::as_u64)
            .map(|x| x as u8);
        def.enc_rock = enc.get("rock").and_then(Value::as_u64).unwrap_or(0) as u8;
        def.enc_water = enc.get("water").and_then(Value::as_u64).unwrap_or(0) as u8;
        if def.enc_rock > 0 && !tag_strs.contains("rock") {
            def.printed_icons[Icon::Rock.idx()] += def.enc_rock;
        }
        if def.enc_water > 0 && !tag_strs.contains("water") {
            def.printed_icons[Icon::Water.idx()] += def.enc_water;
        }
    }
    def.base_tags = def.tags.clone();
    def.base_printed_icons = def.printed_icons;
    if id_str == "250" {
        // Base #250 Sea Turtle Tank: tags=[reptile], printed_icons={reptile:1, water:1} (no sea_animal, water=1)
        def.base_tags.retain(|ic| *ic == Icon::Reptile);
        def.base_printed_icons = [0; Icon::COUNT];
        def.base_printed_icons[Icon::Reptile.idx()] = 1;
        def.base_printed_icons[Icon::Water.idx()] = 1;
    }

    // Accommodations
    if let Some(accs) = v.get("accommodations").and_then(Value::as_array) {
        for a in accs {
            let kind = match a.get("type").and_then(Value::as_str).expect("acc type") {
                "petting_zoo" => AccommodationKind::PettingZoo,
                "reptile_house" => AccommodationKind::ReptileHouse,
                "large_bird_aviary" => AccommodationKind::Aviary,
                "aquarium" => AccommodationKind::Aquarium,
                other => panic!("unknown accommodation type {other} on {id_str}"),
            };
            let capacity = a.get("capacity").and_then(Value::as_u64).unwrap_or(0) as u8;
            def.accommodations.push(Accommodation { kind, capacity });
        }
    }

    // Animal requirements (Marine format)
    if let Some(reqs) = v.get("requirements").and_then(Value::as_array) {
        for r in reqs {
            if let Some(rs) = r.as_str() {
                let req = match rs {
                    "partner_zoo" => AnimalReq::PartnerZoo,
                    "animals_ii" => AnimalReq::AnimalsII,
                    "reputation_3" => AnimalReq::Reputation3,
                    "university" => AnimalReq::University,
                    other => AnimalReq::Icon(
                        Icon::parse(other)
                            .unwrap_or_else(|| panic!("unknown animal req {other} on {id_str}")),
                    ),
                };
                def.animal_reqs.push(req);
            }
        }
    }

    // Sponsor requirements (Marine format)
    if let Some(sreqs) = v.get("sponsor_requirements").and_then(Value::as_array) {
        for r in sreqs {
            let op = r.get("op").and_then(Value::as_str).expect("sreq op");
            let count = r.get("count").and_then(Value::as_i64).unwrap_or(0);
            let sr = match op {
                "icon_count_at_least" => {
                    let tag = r.get("tag").and_then(Value::as_str).expect("sreq tag");
                    SponsorReq::IconAtLeast(Icon::parse(tag).expect("sreq icon"), count as u8)
                }
                "building_count_at_least" => {
                    let b = r
                        .get("building")
                        .and_then(Value::as_str)
                        .expect("sreq building");
                    SponsorReq::BuildingAtLeast(
                        BuildingKind::parse(b).expect("sreq bkind"),
                        count as u8,
                    )
                }
                "owned_partner_zoos_at_least" => SponsorReq::PartnerZoosAtLeast(count as u8),
                "action_card_upgraded" => {
                    let a = r.get("action").and_then(Value::as_str).expect("sreq act");
                    SponsorReq::ActionUpgraded(ActionKind::parse(a).expect("sreq action"))
                }
                "track_at_most" => {
                    let tr = r.get("track").and_then(Value::as_str).expect("sreq track");
                    assert_eq!(tr, "appeal");
                    SponsorReq::TrackAtMostAppeal(count as i32)
                }
                "track_at_least" => {
                    let tr = r.get("track").and_then(Value::as_str).expect("sreq track");
                    assert_eq!(tr, "reputation");
                    SponsorReq::TrackAtLeastReputation(count as i32)
                }
                other => panic!("unknown sponsor req op {other} on {id_str}"),
            };
            def.sponsor_reqs.push(sr);
        }
    }

    // Marine abilities & reef abilities
    if let Some(abs) = v.get("marine_abilities").and_then(Value::as_array) {
        for a in abs {
            let kind = a.get("type").and_then(Value::as_str).expect("ab type");
            let ab = AnimalAbility::parse(kind, a.get("value"))
                .unwrap_or_else(|e| panic!("{e} on {id_str}"));
            if let AnimalAbility::FlockAnimal(n) = ab {
                def.flock_size = Some(n);
            }
            def.marine_abilities.push(ab);
        }
    }
    if let Some(rabs) = v.get("reef_abilities").and_then(Value::as_array) {
        for a in rabs {
            let kind = a.get("type").and_then(Value::as_str).expect("reef ab type");
            let ab = AnimalAbility::parse(kind, a.get("value"))
                .unwrap_or_else(|e| panic!("{e} on {id_str}"));
            def.reef_abilities.push(ab);
        }
    }

    // Sponsor marine_building (matching `actions/sponsors.py:18-26` + `#281` Arcade)
    if let Some(mb) = v.get("marine_building").and_then(Value::as_object) {
        let size = mb.get("size").and_then(Value::as_u64).expect("mb size") as u8;
        let shape = parse_coords_array(mb.get("cells").expect("mb cells"));
        let placement = mb.get("placement").and_then(Value::as_object);
        let need_rock = mb
            .get("adjacentRockHexes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .max(
                placement
                    .and_then(|p| p.get("adjacentRockHexes"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            ) as u8;
        let need_water = mb
            .get("adjacentWaterHexes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .max(
                placement
                    .and_then(|p| p.get("adjacentWaterHexes"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            ) as u8;
        let min_border = placement
            .and_then(|p| p.get("minBorderHexes"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u8;
        let shape_idx = sponsor_shapes.len();
        // Marine always uses reflect=true inside Zoo.legal_placements!
        sponsor_shapes.push(precompute_shape_positions(map0_bits, &shape, true));
        let base_need_water = match id_str {
            "250" => 1,
            _ => need_water,
        };
        let base_needs_adjacency = id_str != "257";
        def.marine_building = Some(MarineBuildingSpec {
            size,
            shape,
            need_rock,
            need_water,
            base_need_water,
            base_needs_adjacency,
            min_border,
            shape_idx,
            is_tunnel: id_str == "279",
        });
    }

    // Project / Endgame raw JSON (typed specs resolved in pass 2 once str_to_id is complete)
    if def.card_type == CardType::Project {
        def.project_category = v.get("category").and_then(Value::as_str).map(|s| match s {
            "base" => ProjectCategory::Base,
            "release" => ProjectCategory::Release,
            "breed" => ProjectCategory::Breed,
            "normal" => ProjectCategory::Normal,
            "management" => ProjectCategory::Management,
            other => panic!("unknown project category {other}"),
        });
        def.project_icon = v.get("icon").and_then(Value::as_str).and_then(Icon::parse);
        def.raw_project = Some(v.clone());
    } else if def.card_type == CardType::Endgame {
        def.raw_endgame_metric = v.get("metric").cloned();
        def.raw_endgame_scoring = v.get("scoring").cloned();
    }

    def
}

fn load_one_map(root: &Value, map_id: MapId) -> Result<Map0Def, String> {
    let key = map_id.as_str();
    let m0 = root["maps"]
        .get(key)
        .ok_or_else(|| format!("missing map {key} in marine-maps.json"))?;

    let mut cell_rows: Vec<(i8, i8, Terrain, Option<PlacementBonus>, bool)> =
        Vec::with_capacity(N_CELLS);
    for c in m0["cells"].as_array().ok_or("map0 cells not array")? {
        let arr = c.as_array().ok_or("cell not array")?;
        let q = arr[0].as_i64().ok_or("q")? as i8;
        let r = arr[1].as_i64().ok_or("r")? as i8;
        let terrain = match arr[2].as_str().ok_or("terrain")? {
            "land" | "plain" => Terrain::Plain,
            "water" => Terrain::Water,
            "rock" => Terrain::Rock,
            other => return Err(format!("unknown terrain {other}")),
        };
        let bonus = match arr[3].as_str() {
            Some(bs) if !bs.is_empty() => Some(
                PlacementBonus::from_marine_key(bs)
                    .ok_or_else(|| format!("unknown map0 bonus {bs}"))?,
            ),
            _ => None,
        };
        let build2_only = arr[4].as_bool().unwrap_or(false);
        cell_rows.push((q, r, terrain, bonus, build2_only));
    }
    if cell_rows.len() != N_CELLS {
        return Err(format!(
            "expected {N_CELLS} cells in map0, got {}",
            cell_rows.len()
        ));
    }
    // Sort lexicographically by (q, r) to match `encode.CELLS = sorted(MAP0.cells)`!
    cell_rows.sort_by_key(|&(q, r, _, _, _)| (q, r));

    let cells: [Map0Cell; N_CELLS] = std::array::from_fn(|i| {
        let (q, r, terrain, bonus, build2_only) = cell_rows[i];
        Map0Cell {
            id: CellId(i as u8),
            q,
            r,
            terrain,
            bonus,
            build2_only,
        }
    });

    let bits = Map0BitTables::build(&cells);

    // Precompute the 12 Marine standard/special shapes (exact match to `hexmap.MARINE_SHAPES`)
    let marine_base_shapes: [&[(i8, i8)]; 12] = [
        &[(0, 0)],                                  // 0: enclosure 1
        &[(0, 0), (1, 0)],                          // 1: enclosure 2
        &[(0, 0), (1, 0), (0, 1)],                  // 2: enclosure 3
        &[(0, 0), (1, 0), (0, 1), (1, 1)],          // 3: enclosure 4 (Marine)
        &[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)],  // 4: enclosure 5 (Marine)
        &[(0, 0)],                                  // 5: kiosk 1
        &[(0, 0)],                                  // 6: pavilion 1
        &[(0, 0), (1, -1), (2, -1)],                // 7: petting_zoo 3
        &[(0, 0), (0, 1), (1, 0), (2, -1), (2, 0)], // 8: reptile_house 5 (Marine)
        &[(0, 0), (0, 1), (1, 0), (1, 1), (2, -1)], // 9: aviary 5 (Marine)
        &[(0, 0), (1, 0)],                          // 10: small_aquarium 2
        &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 1)],  // 11: large_aquarium 5
    ];
    let std_shapes: Vec<ShapePositions> = marine_base_shapes
        .iter()
        .map(|s| precompute_shape_positions(&bits, s, true))
        .collect();

    // Precompute the 12 Base standard/special shapes (exact match to `hexmap.SHAPES`, `reflect=false`)
    let base_game_shapes: [&[(i8, i8)]; 12] = [
        &[(0, 0)],                                     // 0: enclosure 1
        &[(0, 0), (1, 0)],                             // 1: enclosure 2
        &[(0, 0), (1, 0), (0, 1)],                     // 2: enclosure 3
        &[(0, 0), (1, -1), (1, 0), (2, -1)],           // 3: enclosure 4 (Base)
        &[(0, 0), (1, -1), (1, 0), (2, -1), (2, 0)],   // 4: enclosure 5 (Base)
        &[(0, 0)],                                     // 5: kiosk 1
        &[(0, 0)],                                     // 6: pavilion 1
        &[(0, 0), (1, -1), (2, -1)],                   // 7: petting_zoo 3
        &[(0, 0), (-1, 0), (-1, 1), (1, -1), (1, 0)],  // 8: reptile_house 5 (Base)
        &[(0, 0), (-1, 0), (1, -1), (-1, 1), (0, 1)],  // 9: aviary 5 (Base)
        &[(0, 0), (1, 0)],                             // 10: small_aquarium 2
        &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 1)],     // 11: large_aquarium 5
    ];
    let base_std_shapes: Vec<ShapePositions> = base_game_shapes
        .iter()
        .map(|s| precompute_shape_positions(&bits, s, false))
        .collect();

    let enclosure_shape_keys = [
        shape_key_coords(marine_base_shapes[1]),
        shape_key_coords(marine_base_shapes[2]),
        shape_key_coords(marine_base_shapes[3]),
        shape_key_coords(marine_base_shapes[4]),
    ];

    // Parse map0 tokens (7 pairs of [immediate, income])
    let tok_arr = m0["tokens"].as_array().ok_or("map0 tokens not array")?;
    if tok_arr.len() != 7 {
        return Err(format!("expected 7 map0 tokens, got {}", tok_arr.len()));
    }
    let mut tokens_vec: Vec<MapTokenPair> = Vec::with_capacity(7);
    for pair in tok_arr {
        let p = pair.as_array().ok_or("token pair not array")?;
        tokens_vec.push((parse_map_reward_list(&p[0])?, parse_map_reward_list(&p[1])?));
    }
    let tokens: [MapTokenPair; 7] = tokens_vec.try_into().map_err(|_| "7 tokens")?;
    // Exact Base `tables.MAPS` left-edge tokens (immediate, repeats_every_break) for the 10 Base maps.
    let base_tokens: [(MapRewardList, bool); 7] = {
        let t0: MapRewardList = smallvec::smallvec![MapReward::Snap];
        let t1: MapRewardList = smallvec::smallvec![MapReward::Gain(ResourceKind::Enclosure, 2)];
        let t2: MapRewardList = smallvec::smallvec![MapReward::Gain(ResourceKind::Money, 5)];
        let (t3, t3_rep): (MapRewardList, bool) = match map_id {
            MapId::Plan1 => (smallvec::smallvec![MapReward::Gain(ResourceKind::SponsorForMoney, 1)], true),
            MapId::Plan2 => (smallvec::smallvec![MapReward::Gain(ResourceKind::Conservation, 1)], false),
            MapId::Plan3 => (smallvec::smallvec![MapReward::OptionalExtraAction], false),
            MapId::Plan4 => (smallvec::smallvec![MapReward::Gain(ResourceKind::University, 1)], false),
            MapId::Plan5 => (smallvec::smallvec![MapReward::Gain(ResourceKind::SpecialEnclosure, 1)], false),
            MapId::Plan6 => (smallvec::smallvec![MapReward::Gain(ResourceKind::Clever, 2)], true),
            MapId::Plan7 => (smallvec::smallvec![MapReward::OptionalPouch(2)], true),
            MapId::Plan8 => (smallvec::smallvec![MapReward::Gain(ResourceKind::PartnerZoo, 1)], false),
            _ => (smallvec::smallvec![MapReward::Gain(ResourceKind::Conservation, 1)], true),
        };
        let t4: MapRewardList = if map_id == MapId::PlanA {
            smallvec::smallvec![MapReward::Gain(ResourceKind::Reputation, 2)]
        } else {
            smallvec::smallvec![MapReward::Gain(ResourceKind::Worker, 1)]
        };
        let t5: MapRewardList = smallvec::smallvec![MapReward::Gain(ResourceKind::Money, 12)];
        let t6: MapRewardList = smallvec::smallvec![MapReward::Gain(ResourceKind::XToken, 3)];
        [
            (t0, true),
            (t1, true),
            (t2, true),
            (t3, t3_rep),
            (t4, false),
            (t5, false),
            (t6, false),
        ]
    };

    let pz_arr = m0["partner_zoo_slots"]
        .as_array()
        .ok_or("partner_zoo_slots not array")?;
    let mut pz_vec = Vec::with_capacity(4);
    for slot in pz_arr {
        pz_vec.push(parse_map_reward_list(slot)?);
    }
    let partner_zoo_slots: [MapRewardList; 4] =
        pz_vec.try_into().map_err(|_| "4 partner zoo slots")?;

    let uni_arr = m0["university_slots"]
        .as_array()
        .ok_or("university_slots not array")?;
    let mut uni_vec = Vec::with_capacity(3);
    for slot in uni_arr {
        uni_vec.push(parse_map_reward_list(slot)?);
    }
    let university_slots: [MapRewardList; 3] =
        uni_vec.try_into().map_err(|_| "3 university slots")?;

    let last_worker = parse_map_reward_list(&m0["last_worker"])?;
    let mut prebuilt = SmallVec::new();
    if let Some(arr) = m0.get("prebuilt").and_then(Value::as_array) {
        for item in arr {
            let pair = item.as_array().ok_or("prebuilt item not array")?;
            let def_s = pair[0].as_str().ok_or("prebuilt def not str")?;
            let (kind, size) = parse_map_building_def(def_s)?;
            let mut mask = 0u64;
            for xy in pair[1].as_array().ok_or("prebuilt cells not array")? {
                let c = xy.as_array().ok_or("prebuilt cell not pair")?;
                let cid = bits
                    .cell_of(c[0].as_i64().unwrap() as i8, c[1].as_i64().unwrap() as i8)
                    .ok_or("prebuilt cell out of map")?;
                mask |= cid.bit();
            }
            prebuilt.push((kind, size, mask));
        }
    }
    let obs_tower_mask = parse_special_mask(&m0["special"], "observation_tower", "cell", &bits);
    let outdoor_area_mask = parse_special_mask(&m0["special"], "outdoor_areas", "cell", &bits);
    let harbor_act_mask = parse_special_mask(
        &m0["special"],
        "commercial_harbor",
        "activationCells",
        &bits,
    );
    let restaurant_mask = parse_special_mask(&m0["special"], "park_restaurant", "cell", &bits);
    let restaurant_adj_mask = bits.neighbors_of_mask(restaurant_mask);
    let institute_act_mask = parse_special_mask(
        &m0["special"],
        "research_institute",
        "activationCells",
        &bits,
    );
    let ice_cream_mask = parse_special_mask(&m0["special"], "ice_cream_parlors", "cells", &bits);
    let hollywood_mask = parse_special_mask(&m0["special"], "hollywood_hills", "cells", &bits);
    let ai_markers_mask = parse_special_mask(&m0["special"], "artificial_intelligence", "cells", &bits);

    let worker_slots = if let Some(ws_obj) = m0.get("worker_slots").and_then(Value::as_object) {
        let mut arr: [MapRewardList; 5] = Default::default();
        for (k, v) in ws_obj {
            if let Ok(idx) = k.parse::<usize>() {
                if idx < 5 {
                    arr[idx] = parse_map_reward_list(v)?;
                }
            }
        }
        Some(arr)
    } else {
        None
    };

    let full_coverage = if let Some(fc) = m0.get("full_coverage") {
        if fc.is_null() {
            None
        } else {
            Some(parse_map_reward_list(fc)?)
        }
    } else {
        None
    };

    let mut paired_development: SmallVec<[PairedDevReward; 3]> = SmallVec::new();
    if let Some(pd_arr) = m0.get("paired_development").and_then(Value::as_array) {
        for item in pd_arr {
            let ordinal = item["ordinal"].as_u64().ok_or("pd ordinal")? as u8;
            let req_pz = item["requiredPartnerZoos"].as_u64().ok_or("pd pz")? as u8;
            let req_uni = item["requiredUniversities"].as_u64().ok_or("pd uni")? as u8;
            let effects = parse_map_reward_list(&item["effects"])?;
            paired_development.push(PairedDevReward {
                ordinal,
                req_pz,
                req_uni,
                effects,
            });
        }
    }

    let mut regions: SmallVec<[RegionDef; 4]> = SmallVec::new();
    if m0["special"].get("id").and_then(Value::as_str) == Some("drawing_board_regions") {
        if let Some(reg_arr) = m0["special"].get("regions").and_then(Value::as_array) {
            for r in reg_arr {
                let rid = RegionId::parse(r["id"].as_str().ok_or("region id")?)
                    .ok_or("unknown region id")?;
                let mut mask = 0u64;
                for pair in r["cells"].as_array().ok_or("region cells")? {
                    let c = pair.as_array().ok_or("region cell pair")?;
                    let cid = bits
                        .cell_of(c[0].as_i64().unwrap() as i8, c[1].as_i64().unwrap() as i8)
                        .ok_or("region cell out of map")?;
                    mask |= cid.bit();
                }
                let immediate = parse_map_reward_list(&r["immediateOnTransitionToComplete"])?;
                let income = parse_map_reward_list(&r["incomeWhileComplete"])?;
                regions.push(RegionDef {
                    id: rid,
                    cells_mask: mask,
                    immediate,
                    income,
                });
            }
        }
    }

    let mut continent_areas = [0u64; 5];
    let mut has_continent_areas = false;
    if m0["special"].get("id").and_then(Value::as_str) == Some("geographical_zoo") {
        if let Some(ca_arr) = m0["special"].get("continentAreas").and_then(Value::as_array) {
            for area in ca_arr {
                let cont = Continent::parse(area["continent"].as_str().ok_or("ca cont")?)
                    .ok_or("unknown continent in continentAreas")?;
                let mut mask = 0u64;
                for s in area["cells"].as_array().ok_or("ca cells")? {
                    let parts: Vec<&str> = s.as_str().ok_or("ca cell str")?.split(',').collect();
                    let q: i8 = parts[0].parse().map_err(|_| "ca q")?;
                    let r: i8 = parts[1].parse().map_err(|_| "ca r")?;
                    let cid = bits.cell_of(q, r).ok_or("ca cell out of map")?;
                    mask |= cid.bit();
                }
                continent_areas[cont.idx()] = mask;
                has_continent_areas = true;
            }
        }
    }

    let is_lagoon = m0["special"].get("id").and_then(Value::as_str) == Some("lagoon");
    let mut base_prebuilt = prebuilt.clone();
    if map_id == MapId::PlanA && base_prebuilt.len() == 2 {
        // Base `maps.py`: Plan A prebuilt puts Kiosk (0,3) first, then Enclosure3 [(0,4),(0,5),(1,4)].
        base_prebuilt.swap(0, 1);
    }

    Ok(Map0Def {
        cells,
        bits,
        std_shapes,
        base_std_shapes,
        sponsor_shapes: Vec::new(),
        base_sponsor_shapes: Vec::new(),
        base_tokens,
        base_prebuilt,
        enclosure_shape_keys,
        tokens,
        partner_zoo_slots,
        university_slots,
        last_worker,
        raw_tokens: m0["tokens"].clone(),
        raw_partner_zoo_slots: m0["partner_zoo_slots"].clone(),
        raw_university_slots: m0["university_slots"].clone(),
        raw_last_worker: m0["last_worker"].clone(),
        map_id,
        prebuilt,
        obs_tower_mask,
        outdoor_area_mask,
        harbor_act_mask,
        restaurant_mask,
        restaurant_adj_mask,
        institute_act_mask,
        ice_cream_mask,
        hollywood_mask,
        worker_slots,
        full_coverage,
        paired_development,
        ai_markers_mask,
        regions,
        continent_areas,
        has_continent_areas,
        is_lagoon,
    })
}

fn parse_special_mask(sp: &Value, expected_id: &str, field: &str, bits: &Map0BitTables) -> u64 {
    if sp.get("id").and_then(Value::as_str) != Some(expected_id) {
        return 0;
    }
    let Some(v) = sp.get(field) else {
        return 0;
    };
    let mut mask = 0u64;
    if let Some(arr) = v.as_array() {
        if arr.len() == 2 && arr[0].is_i64() && arr[1].is_i64() {
            if let Some(cid) = bits.cell_of(
                arr[0].as_i64().unwrap() as i8,
                arr[1].as_i64().unwrap() as i8,
            ) {
                mask |= cid.bit();
            }
        } else {
            for item in arr {
                if let Some(pair) = item.as_array() {
                    if let Some(cid) = bits.cell_of(
                        pair[0].as_i64().unwrap() as i8,
                        pair[1].as_i64().unwrap() as i8,
                    ) {
                        mask |= cid.bit();
                    }
                }
            }
        }
    }
    mask
}

fn load_all_maps(data_dir: &Path) -> Result<[Map0Def; MapId::COUNT], String> {
    let raw = std::fs::read_to_string(data_dir.join("marine-maps.json"))
        .map_err(|e| format!("read marine-maps.json: {e}"))?;
    let root: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse marine-maps.json: {e}"))?;
    let mut vec = Vec::with_capacity(MapId::COUNT);
    for id in MapId::ALL_25 {
        vec.push(load_one_map(&root, id)?);
    }
    vec.try_into().map_err(|_| format!("expected {} maps", MapId::COUNT))
}

pub fn load_game_data(data_dir: &Path) -> Result<GameData, String> {
    let mut maps = load_all_maps(data_dir)?;
    let mut sponsor_shapes: Vec<ShapePositions> = Vec::new();

    // 1. Load cards.json to get exact base card ID list (235) + promo #281/#282 raw definitions
    let cards_raw = std::fs::read_to_string(data_dir.join("cards.json"))
        .map_err(|e| format!("read cards.json: {e}"))?;
    let cards_json: Value =
        serde_json::from_str(&cards_raw).map_err(|e| format!("parse cards.json: {e}"))?;
    let mut base_ids: Vec<String> = Vec::new();
    let mut base_cards_map: HashMap<String, Value> = HashMap::new();
    let mut promo_281_282: BTreeMap<String, Value> = BTreeMap::new();
    for c in cards_json["cards"]
        .as_array()
        .ok_or("cards.json cards not array")?
    {
        let cid = c["id"].as_str().ok_or("card id")?.to_string();
        if c.get("base_game").and_then(Value::as_bool).unwrap_or(false) {
            base_ids.push(cid.clone());
            base_cards_map.insert(cid.clone(), c.clone());
        }
        if cid == "281" || cid == "282" {
            let mut obj = c.clone();
            if cid == "281" {
                obj["marine_building"] = serde_json::json!({"size": 1, "cells": [[0, 0]]});
            }
            obj["sponsor_requirements"] = serde_json::json!([]);
            promo_281_282.insert(cid, obj);
        }
    }
    base_ids.sort();

    // Synthesize Promo #561 (Capybara) exactly matching `cards.py:55-61`
    let capybara = serde_json::json!({
        "id": "561",
        "type": "animal",
        "name": "Capybara",
        "size": 1,
        "cost": 7,
        "appeal": 0,
        "conservation": 0,
        "reputation": 0,
        "wave": false,
        "reef_dweller": false,
        "tags": ["pet"],
        "requirements": [],
        "enclosure": {"rock": 0, "water": 0},
        "accommodations": [{"type": "petting_zoo", "capacity": 1}],
        "marine_abilities": [
            {"type": "petting_zoo_animal", "value": null},
            {"type": "water_affinity", "value": 2}
        ]
    });

    // 2. Load marine-opening.json (296 cards)
    let mo_raw = std::fs::read_to_string(data_dir.join("marine-opening.json"))
        .map_err(|e| format!("read marine-opening.json: {e}"))?;
    let mo_json: Value =
        serde_json::from_str(&mo_raw).map_err(|e| format!("parse marine-opening.json: {e}"))?;
    let mo_map = mo_json["cards"]
        .as_object()
        .ok_or("marine-opening cards not object")?;

    // 3. Reconstruct exact v17 `encode.CARD_IDS` ordering:
    //    sorted(base 235) + sorted(marine \ base 61) + ["281", "282", "561"]
    let base_set: HashSet<&str> = base_ids.iter().map(String::as_str).collect();
    let mut marine_extra: Vec<String> = mo_map
        .keys()
        .filter(|k| !base_set.contains(k.as_str()))
        .cloned()
        .collect();
    marine_extra.sort();

    let mut ordered_ids: Vec<String> = Vec::with_capacity(N_CARDS - 1);
    ordered_ids.extend(base_ids.iter().cloned());
    ordered_ids.extend(marine_extra);
    ordered_ids.push("281".to_string());
    ordered_ids.push("282".to_string());
    ordered_ids.push("561".to_string());
    if ordered_ids.len() != N_CARDS - 1 {
        return Err(format!(
            "expected {} CARD_IDS, got {}",
            N_CARDS - 1,
            ordered_ids.len()
        ));
    }

    let person_set: HashSet<&str> = PERSON_SPONSOR_STRS.iter().copied().collect();
    let mut cards: Vec<CardDef> = Vec::with_capacity(N_CARDS);
    cards.push(CardDef::empty()); // CardId(0) = NONE
    let mut str_to_id: HashMap<String, CardId> = HashMap::with_capacity(N_CARDS);

    for (idx, cid_str) in ordered_ids.iter().enumerate() {
        let cid = CardId((idx + 1) as u16);
        str_to_id.insert(cid_str.clone(), cid);
        let val = if let Some(v) = mo_map.get(cid_str) {
            v
        } else if let Some(v) = promo_281_282.get(cid_str) {
            v
        } else if cid_str == "561" {
            &capybara
        } else {
            return Err(format!("card {cid_str} missing from all catalogs"));
        };
        let mut def = parse_card_entry(
            cid,
            cid_str,
            val,
            &maps[0].bits,
            &mut sponsor_shapes,
            &person_set,
        );
        def.base_game = base_set.contains(cid_str.as_str());
        cards.push(def);
    }

    // Pass 1b: load `peaceful-alternatives.json` and populate `marine_abilities_peaceful`
    let pa_raw = std::fs::read_to_string(data_dir.join("peaceful-alternatives.json"))
        .map_err(|e| format!("read peaceful-alternatives.json: {e}"))?;
    let pa_json: Value = serde_json::from_str(&pa_raw)
        .map_err(|e| format!("parse peaceful-alternatives.json: {e}"))?;
    let pa_marine = pa_json["rulesets"]["marine"]
        .as_object()
        .ok_or("peaceful-alternatives rulesets.marine missing")?;
    for def in cards.iter_mut().skip(1) {
        def.marine_abilities_peaceful = def.marine_abilities.clone();
        if let Some(pairs) = pa_marine.get(&def.id_str).and_then(Value::as_array) {
            for ab in &mut def.marine_abilities_peaceful {
                for pair in pairs {
                    let arr = pair.as_array().ok_or("peaceful pair not array")?;
                    if arr.len() != 2 {
                        continue;
                    }
                    let n_type = arr[0].get("type").and_then(Value::as_str).unwrap_or("");
                    let n_ab = AnimalAbility::parse(n_type, arr[0].get("value"))?;
                    if *ab == n_ab {
                        let r_type = arr[1].get("type").and_then(Value::as_str).unwrap_or("");
                        let r_ab = AnimalAbility::parse(r_type, arr[1].get("value"))?;
                        *ab = r_ab;
                        break;
                    }
                }
            }
        }
    }

    // Pass 2: assign `lex_rank` and parse typed `ProjectSpec` / `EndgameSpec`
    let mut lex_pairs: Vec<(String, usize)> = cards
        .iter()
        .enumerate()
        .skip(1)
        .map(|(idx, c)| (c.id_str.clone(), idx))
        .collect();
    lex_pairs.sort_by(|a, b| a.0.cmp(&b.0));
    for (rank, (_, idx)) in lex_pairs.into_iter().enumerate() {
        cards[idx].lex_rank = (rank + 1) as u16;
    }

    for def in cards.iter_mut().skip(1) {
        if def.card_type == CardType::Project {
            if let Some(ref raw) = def.raw_project {
                let mut spec = parse_project_spec(raw, &str_to_id)?;
                if let Some(bc) = base_cards_map.get(&def.id_str) {
                    if let Some(bslots) = bc.get("slots").and_then(Value::as_array) {
                        for bs in bslots {
                            let bpos = bs["position"].as_u64().unwrap_or(0) as u8;
                            if let Some(req) = bs.get("required").and_then(Value::as_i64) {
                                if let Some(sl) = spec.slots.iter_mut().find(|s| s.position == bpos) {
                                    sl.base_min_required = req as i32;
                                }
                            }
                        }
                    }
                    if let Some(pb) = bc.get("play_bonus").and_then(Value::as_array) {
                        for pair in pb {
                            if let Some(arr) = pair.as_array() {
                                if let (Some(rk), Some(amt)) = (
                                    arr[0].as_str().and_then(ResourceKind::parse),
                                    arr[1].as_i64(),
                                ) {
                                    spec.base_play_bonus.push((rk, amt as i32));
                                }
                            }
                        }
                    }
                }
                def.project = Some(spec);
            }
        } else if def.card_type == CardType::Endgame {
            if let (Some(ref m), Some(ref s)) = (&def.raw_endgame_metric, &def.raw_endgame_scoring)
            {
                def.endgame = Some(parse_endgame_spec(m, s, &str_to_id)?);
            }
        }
    }

    maps[0].sponsor_shapes = sponsor_shapes;
    // Precompute exact per-map sponsor building footprints for all 25 maps (both Marine reflect=true & Base reflect=false!)
    type RawSponsorShape = (usize, SmallVec<[(i8, i8); 5]>);
    let mut raw_sp_shapes: Vec<RawSponsorShape> = Vec::new();
    for def in cards.iter().skip(1) {
        if let Some(ref mb) = def.marine_building {
            raw_sp_shapes.push((mb.shape_idx, mb.shape.clone()));
        }
    }
    raw_sp_shapes.sort_by_key(|(idx, _)| *idx);
    maps[0].base_sponsor_shapes = raw_sp_shapes
        .iter()
        .map(|(_, sh)| precompute_shape_positions(&maps[0].bits, sh, false))
        .collect();
    for m in maps.iter_mut().skip(1) {
        m.sponsor_shapes = raw_sp_shapes
            .iter()
            .map(|(_, sh)| precompute_shape_positions(&m.bits, sh, true))
            .collect();
        m.base_sponsor_shapes = raw_sp_shapes
            .iter()
            .map(|(_, sh)| precompute_shape_positions(&m.bits, sh, false))
            .collect();
    }

    // 4. Precompute exact sorted initial decks matching `engine.py:73-83`
    // Note: engine.py sorts by card ID string (lexicographical), NOT by CardId(u16)!
    let mut marine_keys_sorted: Vec<&String> = mo_map.keys().collect();
    marine_keys_sorted.sort();

    let mut initial_marine_deck_base = Vec::new();
    let mut initial_final_deck = Vec::new();
    let mut initial_base_projects = Vec::new();
    for k in marine_keys_sorted {
        let cid = str_to_id[k];
        let def = &cards[cid.index()];
        match def.card_type {
            CardType::Animal | CardType::Sponsor => initial_marine_deck_base.push(cid),
            CardType::Project => {
                if def.project_category == Some(ProjectCategory::Base) {
                    initial_base_projects.push(cid);
                } else {
                    initial_marine_deck_base.push(cid);
                }
            }
            CardType::Endgame => initial_final_deck.push(cid),
        }
    }
    let mut initial_base_deck = Vec::new();
    let mut initial_base_final_deck = Vec::new();
    let mut initial_base_projects_base = Vec::new();
    for k in &base_ids {
        let cid = str_to_id[k];
        let def = &cards[cid.index()];
        match def.card_type {
            CardType::Animal | CardType::Sponsor => initial_base_deck.push(cid),
            CardType::Project => {
                if def.project_category == Some(ProjectCategory::Base) {
                    initial_base_projects_base.push(cid);
                } else {
                    initial_base_deck.push(cid);
                }
            }
            CardType::Endgame => initial_base_final_deck.push(cid),
        }
    }

    // Promo packs "all" -> ("arcade", "dice-tower-2024") -> ["281", "282", "561"]
    let promo_arcade_cards = smallvec::smallvec![str_to_id["281"]];
    let promo_dice_tower_cards = smallvec::smallvec![str_to_id["282"], str_to_id["561"]];
    let initial_promo_deck_cards = vec![str_to_id["281"], str_to_id["282"], str_to_id["561"]];

    let req_id = |s: &str| {
        *str_to_id
            .get(s)
            .unwrap_or_else(|| panic!("missing special card {s}"))
    };
    let special = SpecialCardIds {
        c001: req_id("001"),
        c108: req_id("108"),
        c203: req_id("203"),
        c207: req_id("207"),
        c208: req_id("208"),
        c215: req_id("215"),
        c217: req_id("217"),
        c218: req_id("218"),
        c219: req_id("219"),
        c221: req_id("221"),
        c224: req_id("224"),
        c225: req_id("225"),
        c226: req_id("226"),
        c227: req_id("227"),
        c228: req_id("228"),
        c229: req_id("229"),
        c230: req_id("230"),
        c250: req_id("250"),
        c253: req_id("253"),
        c261: req_id("261"),
        c262: req_id("262"),
        c263: req_id("263"),
        c265: req_id("265"),
        c266: req_id("266"),
        c267: req_id("267"),
        c268: req_id("268"),
        c269: req_id("269"),
        c270: req_id("270"),
        c271: req_id("271"),
        c272: req_id("272"),
        c273: req_id("273"),
        c274: req_id("274"),
        c275: req_id("275"),
        c276: req_id("276"),
        c278: req_id("278"),
        c279: req_id("279"),
        c280: req_id("280"),
        c281: req_id("281"),
        c282: req_id("282"),
        c401: req_id("401"),
        c561: req_id("561"),
    };

    // 5. Build canonical 17-way Endgame indices & 16-bit zoo-card belief tag masks.
    let mut final_card_ids: Vec<CardId> = cards
        .iter()
        .skip(1)
        .filter(|c| c.card_type == CardType::Endgame)
        .map(|c| c.id)
        .collect();
    final_card_ids.sort_by_key(|&cid| cards[cid.index()].lex_rank);
    if final_card_ids.len() != 17 {
        return Err(format!(
            "expected 17 Endgame cards in catalog, got {}",
            final_card_ids.len()
        ));
    }
    let mut final_card_slot_lut = vec![-1i8; cards.len()];
    for (slot, &cid) in final_card_ids.iter().enumerate() {
        final_card_slot_lut[cid.index()] = slot as i8;
    }
    let belief_tag_masks: Vec<u16> = cards.iter().map(compute_card_belief_tag_mask).collect();

    Ok(GameData {
        cards,
        str_to_id,
        initial_marine_deck_base,
        initial_promo_deck_cards,
        promo_arcade_cards,
        promo_dice_tower_cards,
        initial_final_deck,
        initial_base_projects,
        initial_base_deck,
        initial_base_final_deck,
        initial_base_projects_base,
        final_card_ids,
        final_card_slot_lut,
        belief_tag_masks,
        maps,
        special,
    })
}

/// Deterministic 16-bit canonical belief tag mask for zoo cards (shared 1:1 with Python BeliefNet).
pub fn compute_card_belief_tag_mask(def: &CardDef) -> u16 {
    if def.id.is_none() || def.card_type == CardType::Endgame {
        return 0;
    }
    let mut m = 0u16;
    if def.printed_icons[Icon::Africa as usize] > 0 {
        m |= 1 << 0;
    }
    if def.printed_icons[Icon::Americas as usize] > 0 {
        m |= 1 << 1;
    }
    if def.printed_icons[Icon::Asia as usize] > 0 {
        m |= 1 << 2;
    }
    if def.printed_icons[Icon::Australia as usize] > 0 {
        m |= 1 << 3;
    }
    if def.printed_icons[Icon::Europe as usize] > 0 {
        m |= 1 << 4;
    }
    if def.printed_icons[Icon::Bird as usize] > 0 {
        m |= 1 << 5;
    }
    if def.printed_icons[Icon::Predator as usize] > 0 {
        m |= 1 << 6;
    }
    if def.printed_icons[Icon::Herbivore as usize] > 0 {
        m |= 1 << 7;
    }
    if def.printed_icons[Icon::Bear as usize] > 0 {
        m |= 1 << 8;
    }
    if def.printed_icons[Icon::Reptile as usize] > 0 {
        m |= 1 << 9;
    }
    if def.printed_icons[Icon::Primate as usize] > 0 {
        m |= 1 << 10;
    }
    if def.printed_icons[Icon::Pet as usize] > 0
        || def.printed_icons[Icon::SeaAnimal as usize] > 0
    {
        m |= 1 << 11;
    }
    if def.card_type == CardType::Sponsor {
        m |= 1 << 12;
    }
    if def.card_type == CardType::Animal && def.appeal >= 6 {
        m |= 1 << 13;
    }
    if def.card_type == CardType::Animal && def.size >= 4 {
        m |= 1 << 14;
    }
    let bit15 = match def.card_type {
        CardType::Animal => {
            def.conservation > 0
                || def.reputation > 0
                || def.reef_dweller
                || def.marine_abilities.iter().any(|a| {
                    matches!(
                        a,
                        AnimalAbility::Conservation(_)
                            | AnimalAbility::Reputation(_)
                            | AnimalAbility::Boost(_)
                            | AnimalAbility::Action(_)
                            | AnimalAbility::Multiplier(_)
                            | AnimalAbility::Determination
                            | AnimalAbility::Clever
                            | AnimalAbility::ExtraShift
                    )
                })
        }
        CardType::Sponsor => {
            def.conservation > 0
                || def.reputation > 0
                || def.printed_icons[Icon::Science as usize] > 0
                || !def.tags.is_empty()
        }
        CardType::Project => true,
        CardType::Endgame => false,
    };
    if bit15 {
        m |= 1 << 15;
    }
    m
}
