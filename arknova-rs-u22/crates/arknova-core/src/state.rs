//! Value-semantic `GameState`, `Player`, `Frame`, `ActionKey`, and canonical JSON parity serializers.

use crate::data::{AnimalAbility, AnimalReq, GameData, MapReward, ProjectEffectSpec};
use crate::hex::Zoo;
use crate::ids::{
    ActionCardVariant, ActionKind, AssocTask, BldgId, BonusTile, BuildingKind, CardId, CellId,
    Continent, ContinentReward, Icon, LastAction, MapId, RegionId, ResourceKind, SupportRow,
    Ruleset, TokenKind, University, WazaKind, MAX_PLAYERS, PROMO_ALL,
};
use crate::rng::GameRng;
use crate::tables as T;
use serde_json::{json, Map, Value};
use smallvec::SmallVec;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CardTokenVal {
    Int(i32),
    Waza(WazaKind),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProjectSlotOwner {
    Player(u8),
    Blocked,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub idx: u8,
    pub is_marine: bool,
    pub zoo: Zoo,
    pub slots: SmallVec<[ActionKind; 5]>,
    pub appeal: i32,
    pub money: i32,
    pub conservation: i32,
    pub reputation: i32,
    pub xtokens: i32,
    /// Bitmask of upgraded actions (`ActionKind::bit()`).
    pub upgraded: u8,
    pub workers: u8,
    /// Workers placed since last break, indexed by `AssocTask::idx()`.
    pub workers_out: [u8; 4],
    pub partner_zoos: SmallVec<[Continent; 4]>,
    pub universities: SmallVec<[University; 4]>,
    pub support_history: Vec<(CardId, SupportRow, String)>,
    pub donations: u8,
    /// `true` while still on the map's left edge.
    pub tokens: [bool; 7],
    pub hand: Vec<CardId>,
    pub public_hand: Vec<CardId>,
    pub zoo_cards: Vec<CardId>,
    pub final_cards: SmallVec<[CardId; 4]>,
    /// `(animal_cid, building_id, spaces_used)`.
    pub housing: SmallVec<[(CardId, BldgId, u8); 24]>,
    pub aquarium_animals: SmallVec<[CardId; 12]>,
    pub aquarium_built: bool,
    /// Action card tokens indexed by `ActionKind::idx()`.
    pub action_tokens: [SmallVec<[TokenKind; 4]>; 5],
    pub card_tokens: SmallVec<[(CardId, CardTokenVal); 4]>,
    pub tucked: Vec<CardId>,
    pub marine_pouches: SmallVec<[(CardId, SmallVec<[CardId; 4]>); 4]>,
    pub full_cover_scored: bool,
    pub last_action: Option<LastAction>,
    /// 0 = none (not present in Python dict), 1..=4 = drafted variant. Indexed by `ActionKind::idx()`.
    pub action_variants: [u8; 5],
    pub camouflages: SmallVec<[CardId; 4]>,
    /// Bitmasks of `BonusTile::bit()`.
    pub claimed_track_tiles: u16,
    pub used_track_tiles: u16,
    pub discard_boost_unlocked: bool,
    /// Bitmask of claimed `paired_development` ordinals (`1 << ordinal`).
    pub development_claims: u8,
    /// Plan 11 (Caves): up to 3 face-down stored cards (`+2` money per break each).
    pub stored_cards: SmallVec<[CardId; 3]>,
    /// Plan 10 (Rescue Station): up to 3 rescued animals in `zoo_cards` (no enclosure, excluded from release/reef/etc.).
    pub rescued_animals: SmallVec<[CardId; 3]>,
    /// Plan 9 (Geographical Zoo): bitmask of claimed `Continent::idx()`.
    pub claimed_continents: u8,
    pub turns_taken: u16,
}

impl Player {
    pub fn new(idx: u8, slots: SmallVec<[ActionKind; 5]>) -> Self {
        Self {
            idx,
            is_marine: true,
            zoo: Zoo::new(),
            slots,
            appeal: idx as i32,
            money: T::START_MONEY,
            conservation: 0,
            reputation: 1,
            xtokens: 0,
            upgraded: 0,
            workers: 1,
            workers_out: [0; 4],
            partner_zoos: SmallVec::new(),
            universities: SmallVec::new(),
            support_history: Vec::new(),
            donations: 0,
            tokens: [true; 7],
            hand: Vec::new(),
            public_hand: Vec::new(),
            zoo_cards: Vec::new(),
            final_cards: SmallVec::new(),
            housing: SmallVec::new(),
            aquarium_animals: SmallVec::new(),
            aquarium_built: false,
            action_tokens: Default::default(),
            card_tokens: SmallVec::new(),
            tucked: Vec::new(),
            marine_pouches: SmallVec::new(),
            full_cover_scored: false,
            last_action: None,
            action_variants: [0; 5],
            camouflages: SmallVec::new(),
            claimed_track_tiles: 0,
            used_track_tiles: 0,
            discard_boost_unlocked: false,
            development_claims: 0,
            stored_cards: SmallVec::new(),
            rescued_animals: SmallVec::new(),
            claimed_continents: 0,
            turns_taken: 0,
        }
    }

    #[inline]
    pub fn is_upgraded(&self, action: ActionKind) -> bool {
        (self.upgraded & action.bit()) != 0
    }

    #[inline]
    pub fn upgrade_count(&self) -> u32 {
        self.upgraded.count_ones()
    }

    #[inline]
    pub fn set_upgraded(&mut self, action: ActionKind) {
        self.upgraded |= action.bit();
    }

    #[inline]
    pub fn has_card(&self, cid: CardId) -> bool {
        self.zoo_cards.contains(&cid)
    }

    #[inline]
    pub fn is_rescued(&self, cid: CardId) -> bool {
        self.rescued_animals.contains(&cid)
    }

    #[inline]
    pub fn has_claimed_continent(&self, c: Continent) -> bool {
        (self.claimed_continents & (1u8 << c.idx())) != 0
    }

    #[inline]
    pub fn claim_continent(&mut self, c: Continent) {
        self.claimed_continents |= 1u8 << c.idx();
    }

    /// Exact match to Python `Player.action_power(action)` (`state.py:82-90`), including Plan 12 AI markers.
    #[inline]
    pub fn action_power(&self, action: ActionKind, data: &GameData) -> i32 {
        let slot = self
            .slots
            .iter()
            .position(|&a| a == action)
            .expect("action not in slots");
        let markers = data.map(self.zoo.map_id).ai_markers_mask;
        if markers == 0 {
            return (slot + 1) as i32;
        }
        let mut count = (self.zoo.occ_mask & markers).count_ones() as usize;
        if self.universities.len() >= 2 {
            count += 1;
        }
        if self.workers >= 3 {
            count += 1;
        }
        const TABLE: [[i32; 5]; 5] = [
            [1, 2, 3, 4, 5],
            [2, 2, 3, 4, 5],
            [3, 3, 3, 4, 5],
            [3, 3, 3, 5, 5],
            [3, 3, 3, 6, 6],
        ];
        TABLE[count.min(4)][slot]
    }

    #[inline]
    pub fn has_track_tile(&self, tile: BonusTile) -> bool {
        let b = tile.bit();
        (self.claimed_track_tiles & b) != 0 && (self.used_track_tiles & b) == 0
    }

    #[inline]
    pub fn has_claimed_tile(&self, tile: BonusTile) -> bool {
        (self.claimed_track_tiles & tile.bit()) != 0
    }

    #[inline]
    pub fn claim_track_tile(&mut self, tile: BonusTile) {
        self.claimed_track_tiles |= tile.bit();
    }

    #[inline]
    pub fn mark_track_tile_used(&mut self, tile: BonusTile) {
        self.used_track_tiles |= tile.bit();
    }

    #[inline]
    pub fn slot_strength(&self, action: ActionKind) -> i32 {
        self.slots
            .iter()
            .position(|&a| a == action)
            .map(|i| (i + 1) as i32)
            .expect("action missing from slots")
    }

    #[inline]
    pub fn active_workers(&self) -> u8 {
        let out: u8 = self.workers_out.iter().sum();
        self.workers.saturating_sub(out)
    }

    #[inline]
    pub fn hand_limit(&self) -> usize {
        let base = if self.universities.contains(&University::Hand) {
            T::HAND_LIMIT_UNIVERSITY
        } else {
            T::HAND_LIMIT
        };
        base + usize::from(self.has_claimed_tile(BonusTile::SnapAndHandLimit1))
    }

    #[inline]
    pub fn victory_points(&self) -> i32 {
        T::victory_points(self.appeal, self.conservation)
    }

    #[inline]
    pub fn projects_supported(&self) -> usize {
        if self.is_marine {
            self.support_history.len()
        } else {
            self.tokens.iter().filter(|&&t| !t).count()
        }
    }

    /// Exact match to `cards.icons_ro(player)` in both Marine Worlds and Base game.
    pub fn icons(&self, data: &GameData) -> [u8; Icon::COUNT] {
        let mut counts = [0u8; Icon::COUNT];
        for &cid in &self.zoo_cards {
            let p = data.card(cid).printed_icons_for(self.is_marine);
            for i in 0..Icon::COUNT {
                counts[i] += p[i];
            }
        }
        for &c in &self.partner_zoos {
            counts[c.to_icon().idx()] += 1;
        }
        for &u in &self.universities {
            match u {
                University::Hand => {}
                University::Science2 => counts[Icon::Science.idx()] += 2,
                University::ScienceRep => counts[Icon::Science.idx()] += 1,
                other => {
                    counts[Icon::Science.idx()] += 1;
                    if let Some(icon) = other.animal_icon() {
                        counts[icon.idx()] += 1;
                    }
                }
            }
        }
        if self.is_marine {
            let aquariums = self.zoo.aquariums;
            if aquariums > 0 {
                counts[Icon::Water.idx()] += aquariums;
            }
        }
        counts
    }

    pub fn card_token_int(&self, cid: CardId) -> i32 {
        for &(k, v) in &self.card_tokens {
            if k == cid {
                if let CardTokenVal::Int(n) = v {
                    return n;
                }
            }
        }
        0
    }

    pub fn set_card_token(&mut self, cid: CardId, val: CardTokenVal) {
        for (k, v) in &mut self.card_tokens {
            if *k == cid {
                *v = val;
                return;
            }
        }
        self.card_tokens.push((cid, val));
    }

    pub fn dec_card_token(&mut self, cid: CardId) {
        for (k, v) in &mut self.card_tokens {
            if *k == cid {
                if let CardTokenVal::Int(ref mut n) = v {
                    debug_assert!(*n > 0);
                    *n -= 1;
                    return;
                }
            }
        }
        panic!("missing int card token for {cid:?}");
    }

    pub fn remove_card_token(&mut self, cid: CardId) {
        if let Some(pos) = self.card_tokens.iter().position(|&(k, _)| k == cid) {
            self.card_tokens.remove(pos);
        }
    }

    pub fn setdefault_card_token(&mut self, cid: CardId, val: CardTokenVal) -> i32 {
        for &(k, v) in &self.card_tokens {
            if k == cid {
                return match v {
                    CardTokenVal::Int(n) => n,
                    CardTokenVal::Waza(_) => 0,
                };
            }
        }
        self.card_tokens.push((cid, val));
        match val {
            CardTokenVal::Int(n) => n,
            CardTokenVal::Waza(_) => 0,
        }
    }

    pub fn waza_kind(&self, c227: CardId) -> Option<WazaKind> {
        if !self.has_card(c227) {
            return None;
        }
        for &(k, v) in &self.card_tokens {
            if k == c227 {
                if let CardTokenVal::Waza(w) = v {
                    return Some(w);
                }
            }
        }
        None
    }

    pub fn housing_of(&self, cid: CardId) -> Option<(BldgId, u8)> {
        self.housing
            .iter()
            .find(|&&(k, _, _)| k == cid)
            .map(|&(_, b, s)| (b, s))
    }

    pub fn set_housing(&mut self, cid: CardId, bid: BldgId, used: u8) {
        for entry in &mut self.housing {
            if entry.0 == cid {
                entry.1 = bid;
                entry.2 = used;
                return;
            }
        }
        self.housing.push((cid, bid, used));
    }

    pub fn remove_housing(&mut self, cid: CardId) {
        if let Some(pos) = self.housing.iter().position(|&(k, _, _)| k == cid) {
            self.housing.remove(pos);
        }
    }

    pub fn add_aquarium_animal(&mut self, cid: CardId) {
        if !self.aquarium_animals.contains(&cid) {
            self.aquarium_animals.push(cid);
        }
    }

    pub fn remove_aquarium_animal(&mut self, cid: CardId) {
        if let Some(pos) = self.aquarium_animals.iter().position(|&c| c == cid) {
            self.aquarium_animals.remove(pos);
        }
    }

    pub fn add_pouch_cards(&mut self, source: CardId, cards: &[CardId]) {
        for (k, v) in &mut self.marine_pouches {
            if *k == source {
                v.extend_from_slice(cards);
                return;
            }
        }
        let mut v = SmallVec::new();
        v.extend_from_slice(cards);
        self.marine_pouches.push((source, v));
    }

    pub fn pop_pouch_cards(&mut self, source: CardId) -> SmallVec<[CardId; 4]> {
        if let Some(pos) = self.marine_pouches.iter().position(|(k, _)| *k == source) {
            self.marine_pouches.remove(pos).1
        } else {
            SmallVec::new()
        }
    }

    pub fn to_snapshot_json(&self, data: &GameData) -> Value {
        let mut workers_out = Map::new();
        for task in AssocTask::ALL_LEX {
            let n = self.workers_out[task.idx()];
            if n > 0 {
                workers_out.insert(task.as_str().to_string(), json!(n));
            }
        }

        let upgraded: Vec<&str> = ActionKind::ALL_LEX
            .iter()
            .copied()
            .filter(|&a| self.is_upgraded(a))
            .map(ActionKind::as_str)
            .collect();

        let mut action_variants = Map::new();
        for a in ActionKind::ALL_LEX {
            let v = self.action_variants[a.idx()];
            if v > 0 {
                action_variants.insert(a.as_str().to_string(), json!(v));
            }
        }

        let mut action_tokens = Map::new();
        for a in ActionKind::ALL_LEX {
            let toks = &self.action_tokens[a.idx()];
            if !toks.is_empty() {
                let arr: Vec<&str> = toks.iter().map(|t| t.as_str()).collect();
                action_tokens.insert(a.as_str().to_string(), json!(arr));
            }
        }

        let mut housing_sorted = self.housing.clone();
        housing_sorted.sort_by_key(|&(cid, _, _)| data.lex_rank(cid));
        let mut housing_map = Map::new();
        for (cid, bid, used) in housing_sorted {
            housing_map.insert(data.id_str(cid).to_string(), json!([bid, used]));
        }

        let mut aq_sorted = self.aquarium_animals.clone();
        aq_sorted.sort_by_key(|&cid| data.lex_rank(cid));
        let aq_arr: Vec<&str> = aq_sorted.iter().map(|&c| data.id_str(c)).collect();

        let mut ct_sorted = self.card_tokens.clone();
        ct_sorted.sort_by_key(|&(cid, _)| data.lex_rank(cid));
        let mut card_tokens = Map::new();
        for (cid, val) in ct_sorted {
            let jv = match val {
                CardTokenVal::Int(n) => json!(n),
                CardTokenVal::Waza(w) => json!(w.as_str()),
            };
            card_tokens.insert(data.id_str(cid).to_string(), jv);
        }

        let mut mp_sorted = self.marine_pouches.clone();
        mp_sorted.sort_by_key(|(cid, _)| data.lex_rank(*cid));
        let mut marine_pouches = Map::new();
        for (cid, tucked) in mp_sorted {
            if !tucked.is_empty() {
                let arr: Vec<&str> = tucked.iter().map(|&c| data.id_str(c)).collect();
                marine_pouches.insert(data.id_str(cid).to_string(), json!(arr));
            }
        }

        let claimed_track_tiles: Vec<&str> = BonusTile::ALL_MARINE_SORTED
            .iter()
            .copied()
            .filter(|&t| (self.claimed_track_tiles & t.bit()) != 0)
            .map(BonusTile::as_str)
            .collect();
        let used_track_tiles: Vec<&str> = BonusTile::ALL_MARINE_SORTED
            .iter()
            .copied()
            .filter(|&t| (self.used_track_tiles & t.bit()) != 0)
            .map(BonusTile::as_str)
            .collect();

        let buildings: Vec<Value> = self
            .zoo
            .buildings
            .iter()
            .map(|b| {
                let mut cells: Vec<[i8; 2]> = Vec::new();
                let mut m = b.cells;
                while m != 0 {
                    let idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let c = &data.map0().cells[idx];
                    cells.push([c.q, c.r]);
                }
                let name_v = if b.name.is_none() {
                    Value::Null
                } else {
                    json!(data.id_str(b.name))
                };
                json!({
                    "id": b.id,
                    "kind": b.kind.as_str(),
                    "size": b.size,
                    "cells": cells,
                    "occupied": b.occupied,
                    "used": b.used,
                    "name": name_v,
                    "extra_size": b.extra_size,
                })
            })
            .collect();

        let support_history: Vec<Value> = self
            .support_history
            .iter()
            .map(|(cid, row, tag)| json!([data.id_str(*cid), row.as_str(), tag]))
            .collect();

        let mut dev_claims: Vec<String> = (1u8..=7)
            .filter(|&ord| (self.development_claims & (1u8 << ord)) != 0)
            .map(|ord| ord.to_string())
            .collect();
        dev_claims.sort();
        let stored_cards_arr: Vec<&str> = self.stored_cards.iter().map(|&c| data.id_str(c)).collect();
        let mut ra_sorted = self.rescued_animals.clone();
        ra_sorted.sort_by_key(|&c| data.lex_rank(c));
        let rescued_arr: Vec<&str> = ra_sorted.iter().map(|&c| data.id_str(c)).collect();
        let mut claimed_cont_arr: Vec<&str> = Continent::ALL
            .iter()
            .copied()
            .filter(|&c| self.has_claimed_continent(c))
            .map(Continent::as_str)
            .collect();
        claimed_cont_arr.sort();

        json!({
            "idx": self.idx,
            "appeal": self.appeal,
            "conservation": self.conservation,
            "victory_points": self.victory_points(),
            "money": self.money,
            "reputation": self.reputation,
            "xtokens": self.xtokens,
            "workers": self.workers,
            "workers_out": workers_out,
            "slots": self.slots.iter().map(|a| a.as_str()).collect::<Vec<_>>(),
            "upgraded": upgraded,
            "action_variants": action_variants,
            "action_tokens": action_tokens,
            "hand": self.hand.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "public_hand": self.public_hand.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "zoo_cards": self.zoo_cards.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "final_cards": self.final_cards.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "housing": housing_map,
            "aquarium_animals": aq_arr,
            "aquarium_built": self.aquarium_built,
            "card_tokens": card_tokens,
            "tucked": self.tucked.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "marine_pouches": marine_pouches,
            "tokens": self.tokens.to_vec(),
            "partner_zoos": self.partner_zoos.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
            "universities": self.universities.iter().map(|u| u.as_str()).collect::<Vec<_>>(),
            "support_history": support_history,
            "donations": self.donations,
            "claimed_track_tiles": claimed_track_tiles,
            "used_track_tiles": used_track_tiles,
            "development_claims": dev_claims,
            "discard_boost_unlocked": self.discard_boost_unlocked,
            "stored_cards": stored_cards_arr,
            "rescued_animals": rescued_arr,
            "claimed_continents": claimed_cont_arr,
            "full_cover_scored": self.full_cover_scored,
            "last_action": self.last_action.map(LastAction::as_str),
            "turns_taken": self.turns_taken,
            "buildings": buildings,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ActionDraftState {
    pub round: u8,
    pub packets: SmallVec<[SmallVec<[ActionCardVariant; 3]>; MAX_PLAYERS]>,
    pub pool: SmallVec<[ActionCardVariant; 14]>,
    pub kept: SmallVec<[SmallVec<[ActionCardVariant; 4]>; MAX_PLAYERS]>,
    pub required: SmallVec<[Option<ActionCardVariant>; MAX_PLAYERS]>,
    pub final_picks: SmallVec<[Option<[ActionCardVariant; 2]>; MAX_PLAYERS]>,
    pub submitted: SmallVec<[bool; MAX_PLAYERS]>,
}

#[derive(Clone, Debug)]
pub struct TurnContext {
    pub action: ActionKind,
    pub after: Vec<Frame>,
    pub xtoken: bool,
    pub base_strength: i32,
    pub strength: i32,
    pub multiplier_left: u8,
    /// Bitmask by seat for `#276` pavilion X-token once-per-action guard.
    pub pavilion_x_paid: u8,
    pub sponsors_income_bonus: Option<(u8, i32)>,
    pub outer: Option<Box<TurnContext>>,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct TurnFlags {
    pub venom_removed_own: bool,
    pub venom_settled: bool,
    pub venom_unpaid: bool,
    pub discard_boost: bool,
    pub harbor_used: bool,
    /// Bitmask by seat for `#276` pavilion X-token once-per-break guard when `state.turn` is None.
    pub break_pavilion_x_paid: u8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MarineEffectSource {
    Card(CardId),
    Static(&'static str),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MarineEffectOp {
    Gain { kind: ResourceKind, amount: i32 },
    MapReward(MapReward),
    RevealSponsor,
    Archaeologist,
    OkapiStable,
    IconTrigger(CardId),
    Clever,
    SponsorImmediate(CardId),
    AnimalEffect(AnimalAbility),
    UniversitySearch(Icon),
    ContinentArrival(Continent),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MarineEffectItem {
    pub source: MarineEffectSource,
    pub op: MarineEffectOp,
}

#[derive(Clone, Debug)]
pub enum ProjectProgramItem {
    Gain { resource: ResourceKind, amount: i32 },
    Effect(ProjectEffectSpec),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BreakIncomeItem {
    Appeal,
    Kiosk,
    Map,
    Region(RegionId),
    Token(u8),
    TokenOnce(u8),
    Sponsor(CardId),
}

impl BreakIncomeItem {
    pub fn kind_str(self) -> &'static str {
        match self {
            Self::Appeal => "appeal",
            Self::Kiosk => "kiosk",
            Self::Map => "map",
            Self::Region(_) => "region",
            Self::Token(_) => "token",
            Self::TokenOnce(_) => "token_once",
            Self::Sponsor(_) => "sponsor",
        }
    }

    pub fn key_string(self, data: &GameData) -> String {
        match self {
            Self::Appeal => "track".to_string(),
            Self::Kiosk | Self::Map => "income".to_string(),
            Self::Region(rid) => rid.as_str().to_string(),
            Self::Token(i) | Self::TokenOnce(i) => i.to_string(),
            Self::Sponsor(cid) => data.id_str(cid).to_string(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SponsorMode {
    Money,
    Cards,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AnimalPhase {
    Play,
    Bonus,
    Take,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DevRewardKind {
    PartnerZooSlots,
    UniversitySlots,
}

#[derive(Clone, Debug)]
pub enum Frame {
    // Setup & draft
    ActionDraft {
        player: u8,
    },
    DraftRound {
        player: u8,
    },
    SetupKeep {
        player: u8,
    },
    // Core turn loop
    Turn {
        player: u8,
    },
    TurnEnd {
        player: u8,
        phase: u8,
    },
    MultiplierRepeat {
        player: u8,
    },
    ExtraAction {
        player: u8,
        owner: u8,
        actions: SmallVec<[ActionKind; 5]>,
        optional: bool,
        borrowed_take_x: bool,
    },
    ExtraEnd {
        player: u8,
        owner: u8,
        phase: u8,
    },
    NextTurn {
        player: u8,
    },
    Break {
        player: u8,
        phase: u8,
        order: SmallVec<[u8; MAX_PLAYERS]>,
    },
    FinalScoring {
        player: u8,
        phase: u8,
    },
    // Break income ordering (map_rules)
    TokenBreakOrder {
        player: u8,
        items: Vec<BreakIncomeItem>,
    },
    BreakIncomeEntry {
        player: u8,
        item: BreakIncomeItem,
    },
    // Shared effect frames
    Upgrade {
        player: u8,
    },
    UpgradeOrWorker {
        player: u8,
    },
    ConservationTile {
        player: u8,
        space: i32,
    },
    ContinueReputation {
        player: u8,
        remaining: i32,
    },
    TakeCard {
        player: u8,
    },
    Clever {
        player: u8,
    },
    FreeBuild {
        player: u8,
        kinds: SmallVec<[(BuildingKind, u8); 2]>,
        left: i32,
    },
    PlaceMultiplier {
        player: u8,
        actions: SmallVec<[ActionKind; 5]>,
    },
    GainPartnerZoo {
        player: u8,
    },
    GainUniversity {
        player: u8,
    },
    DiscardFinal {
        player: u8,
    },
    DiscardHand {
        player: u8,
        count: i32,
        limit: Option<usize>,
    },
    MarineDevRewards {
        player: u8,
        kind: DevRewardKind,
        slot: usize,
    },
    MarineMapReward {
        player: u8,
        reward: MapReward,
    },
    MarineEffectItem {
        player: u8,
        item: MarineEffectItem,
    },
    MarineReefOrder {
        player: u8,
        items: Vec<MarineEffectItem>,
        /// `false` when coming from `_reef_group` (pops directly), `true` when from `queue_marine_effects`.
        is_collector_items: bool,
    },
    MarineReefGroup {
        player: u8,
    },
    // Build action
    ActBuild {
        player: u8,
        budget: i32,
        built: SmallVec<[(BuildingKind, u8); 6]>,
        upgraded: bool,
        normal_done: bool,
        engineer_used: bool,
        variant: u8,
        terrain: i32,
        extra_done: bool,
    },
    BuildContinue {
        player: u8,
    },
    // Cards action
    ActCards {
        player: u8,
        draw: usize,
        discard: usize,
        may_snap: bool,
        upgraded: bool,
        drawn: usize,
        snap_count: u8,
        clever_cost: Option<i32>,
    },
    CardsVariantClever {
        player: u8,
        cost: i32,
        paid: bool,
    },
    // Association action
    ActAssociation {
        player: u8,
        strength: i32,
        remaining: i32,
        used: u8, // bitmask of AssocTask::bit()
        donated: bool,
        side2: bool,
        variant: u8,
    },
    MarineAssociationSurplus {
        player: u8,
    },
    MarineProjectRewardOrder {
        player: u8,
        source: CardId,
        program: Vec<ProjectProgramItem>,
        token: Option<usize>,
    },
    MarineProjectCube {
        player: u8,
        token: usize,
    },
    MarineProjectRewards {
        player: u8,
        source: CardId,
        program: Vec<ProjectProgramItem>,
    },
    MarineProjectEffect {
        player: u8,
        source: CardId,
        item: ProjectProgramItem,
    },
    // Marine & basic ability frames needed by M1.2 (map0 tokens, bonus tiles, cards_2, projects)
    AbSnap {
        player: u8,
        left: i32,
        can_replenish: bool,
        replenish_between: bool,
        mandatory: bool,
    },
    AbHunter {
        player: u8,
        cards: Vec<CardId>,
    },
    AbSun {
        player: u8,
        left: i32,
    },
    MarineDigging {
        player: u8,
        left: i32,
    },
    MarineTakeInRange {
        player: u8,
    },
    MarineReturnWorker {
        player: u8,
    },
    MarineAdapt {
        player: u8,
        count: usize,
    },
    MarineUniversitySearch {
        player: u8,
        icon: Icon,
    },
    MarineMark {
        player: u8,
    },
    Archaeologist {
        player: u8,
    },
    ArchaeologistBonus {
        player: u8,
    },
    PaidSponsor {
        player: u8,
        token_card: Option<CardId>,
        free_people: bool,
    },
    // M1.3: Animals, Relocate, Marine mechanisms, & Abilities
    ActAnimals {
        player: u8,
        remaining: i32,
        played: usize,
        phase: AnimalPhase,
        all_small: bool,
        upgraded: bool,
        variant: u8,
        strength: i32,
    },
    MarineAnimalContinue {
        player: u8,
    },
    MarineAnimalsReputation {
        player: u8,
    },
    MoveAquarium {
        player: u8,
        building: BldgId,
        moved: SmallVec<[CardId; 8]>,
    },
    MoveAnimals {
        player: u8,
        building: BldgId,
    },
    AbDig {
        player: u8,
        left: i32,
    },
    WazaKind {
        player: u8,
    },
    OkapiStable {
        player: u8,
    },
    MarineHunterOffer {
        player: u8,
        count: usize,
    },
    MarineHunterProof {
        player: u8,
        count: usize,
    },
    MarineTrade {
        player: u8,
    },
    MarineSharkAttack {
        player: u8,
        count: usize,
    },
    MarineSawing {
        player: u8,
    },
    MarineGlide {
        player: u8,
        count: usize,
    },
    MarineGlideReward {
        player: u8,
    },
    MarinePouch {
        player: u8,
        source: CardId,
        count: usize,
    },
    MarineScuba {
        player: u8,
        cards: Vec<CardId>,
    },
    MarineSymbiosis {
        player: u8,
        source: CardId,
        trail: SmallVec<[CardId; 8]>,
        choices: Vec<(CardId, usize)>,
    },
    AbPick {
        player: u8,
        cards: Vec<CardId>,
        count: usize,
    },
    AbResist {
        player: u8,
        cards: SmallVec<[CardId; 2]>,
    },
    AbProject {
        player: u8,
        only: Option<CardId>,
    },
    AbBoost {
        player: u8,
        action: ActionKind,
    },
    AbPilferPick {
        player: u8,
        candidates: SmallVec<[u8; MAX_PLAYERS]>,
    },
    AbPilfer {
        player: u8,
        thief: u8,
    },
    MarinePilferConservation {
        player: u8,
    },
    AbHypnosisPick {
        player: u8,
        candidates: SmallVec<[u8; MAX_PLAYERS]>,
        reach: u8,
    },
    MarineHypnosisExecute {
        player: u8,
        owner: u8,
    },
    // M1.4: Sponsors action & Marine sponsor frames
    ActSponsors {
        player: u8,
        strength: i32,
        budget: i32,
        played: usize,
        variant: u8,
        upgraded: bool,
        extra_used: bool,
        coupon: bool,
        mode: Option<SponsorMode>,
    },
    SponsorsContinue {
        player: u8,
    },
    SponsorsMode {
        player: u8,
        strength: i32,
        budget: i32,
        played: usize,
        variant: u8,
        upgraded: bool,
        extra_used: bool,
        coupon: bool,
    },
    SponsorsExtraBefore {
        player: u8,
        strength: i32,
        budget: i32,
        played: usize,
        variant: u8,
        upgraded: bool,
        extra_used: bool,
        coupon: bool,
        mode: Option<SponsorMode>,
    },
    SponsorsExtraAfter {
        player: u8,
        strength: i32,
        budget: i32,
        played: usize,
        variant: u8,
        upgraded: bool,
        extra_used: bool,
        coupon: bool,
        mode: Option<SponsorMode>,
    },
    SponsorsMain {
        player: u8,
        strength: i32,
        budget: i32,
        played: usize,
        variant: u8,
        upgraded: bool,
        extra_used: bool,
        coupon: bool,
        mode: Option<SponsorMode>,
    },
    SponsorsIncomeEnd {
        player: u8,
    },
    SponsorBuilding {
        player: u8,
        card: CardId,
        icons_before: [u8; Icon::COUNT],
        skip_printed: bool,
        base_mode: bool,
    },
    MarineSponsorWaza {
        player: u8,
    },
    MarineSponsorDonate {
        player: u8,
    },
    MarineSponsorPavilions {
        player: u8,
    },
    MarineSponsorExpedition {
        player: u8,
    },
    MarineSponsorExpand {
        player: u8,
    },
    MarineReconstructLift {
        player: u8,
        selected: SmallVec<[BldgId; 3]>,
    },
    MarineReconstructPlace {
        player: u8,
        selected: SmallVec<[BldgId; 3]>,
        placements: SmallVec<[(BldgId, u64); 3]>,
    },
    MarineSponsorPets {
        player: u8,
        cards: Vec<CardId>,
    },
    AbPouch {
        player: u8,
        left: i32,
    },
    Sell {
        player: u8,
    },
    MapStoreCard {
        player: u8,
    },
    MapContinentArrival {
        player: u8,
        continent: Continent,
    },
    MapContinentReward {
        player: u8,
        continents: SmallVec<[Continent; 5]>,
    },
    MapRescueDigging {
        player: u8,
        left: i32,
    },
    MapRescueAnimal {
        player: u8,
        card: CardId,
    },
    MapRegionIncome {
        player: u8,
        region: RegionId,
    },
}

impl Frame {
    #[inline]
    pub fn player(&self) -> u8 {
        match *self {
            Self::ActionDraft { player }
            | Self::DraftRound { player }
            | Self::SetupKeep { player }
            | Self::Turn { player }
            | Self::TurnEnd { player, .. }
            | Self::MultiplierRepeat { player }
            | Self::ExtraAction { player, .. }
            | Self::ExtraEnd { player, .. }
            | Self::NextTurn { player }
            | Self::Break { player, .. }
            | Self::FinalScoring { player, .. }
            | Self::TokenBreakOrder { player, .. }
            | Self::BreakIncomeEntry { player, .. }
            | Self::Upgrade { player }
            | Self::UpgradeOrWorker { player }
            | Self::ConservationTile { player, .. }
            | Self::ContinueReputation { player, .. }
            | Self::TakeCard { player }
            | Self::Clever { player }
            | Self::FreeBuild { player, .. }
            | Self::PlaceMultiplier { player, .. }
            | Self::GainPartnerZoo { player }
            | Self::GainUniversity { player }
            | Self::DiscardFinal { player }
            | Self::DiscardHand { player, .. }
            | Self::MarineDevRewards { player, .. }
            | Self::MarineMapReward { player, .. }
            | Self::MarineEffectItem { player, .. }
            | Self::MarineReefOrder { player, .. }
            | Self::MarineReefGroup { player }
            | Self::ActBuild { player, .. }
            | Self::BuildContinue { player }
            | Self::ActCards { player, .. }
            | Self::CardsVariantClever { player, .. }
            | Self::ActAssociation { player, .. }
            | Self::MarineAssociationSurplus { player }
            | Self::MarineProjectRewardOrder { player, .. }
            | Self::MarineProjectCube { player, .. }
            | Self::MarineProjectRewards { player, .. }
            | Self::MarineProjectEffect { player, .. }
            | Self::AbSnap { player, .. }
            | Self::AbHunter { player, .. }
            | Self::AbSun { player, .. }
            | Self::MarineDigging { player, .. }
            | Self::MarineTakeInRange { player }
            | Self::MarineReturnWorker { player }
            | Self::MarineAdapt { player, .. }
            | Self::MarineUniversitySearch { player, .. }
            | Self::MarineMark { player }
            | Self::Archaeologist { player }
            | Self::ArchaeologistBonus { player }
            | Self::PaidSponsor { player, .. }
            | Self::ActAnimals { player, .. }
            | Self::MarineAnimalContinue { player }
            | Self::MarineAnimalsReputation { player }
            | Self::MoveAquarium { player, .. }
            | Self::MoveAnimals { player, .. }
            | Self::AbDig { player, .. }
            | Self::WazaKind { player }
            | Self::OkapiStable { player }
            | Self::MarineHunterOffer { player, .. }
            | Self::MarineHunterProof { player, .. }
            | Self::MarineTrade { player }
            | Self::MarineSharkAttack { player, .. }
            | Self::MarineSawing { player }
            | Self::MarineGlide { player, .. }
            | Self::MarineGlideReward { player }
            | Self::MarinePouch { player, .. }
            | Self::MarineScuba { player, .. }
            | Self::MarineSymbiosis { player, .. }
            | Self::AbPick { player, .. }
            | Self::AbResist { player, .. }
            | Self::AbProject { player, .. }
            | Self::AbBoost { player, .. }
            | Self::AbPilferPick { player, .. }
            | Self::AbPilfer { player, .. }
            | Self::MarinePilferConservation { player }
            | Self::AbHypnosisPick { player, .. }
            | Self::MarineHypnosisExecute { player, .. }
            | Self::ActSponsors { player, .. }
            | Self::SponsorsContinue { player }
            | Self::SponsorsMode { player, .. }
            | Self::SponsorsExtraBefore { player, .. }
            | Self::SponsorsExtraAfter { player, .. }
            | Self::SponsorsMain { player, .. }
            | Self::SponsorsIncomeEnd { player }
            | Self::SponsorBuilding { player, .. }
            | Self::MarineSponsorWaza { player }
            | Self::MarineSponsorDonate { player }
            | Self::MarineSponsorPavilions { player }
            | Self::MarineSponsorExpedition { player }
            | Self::MarineSponsorExpand { player }
            | Self::MarineReconstructLift { player, .. }
            | Self::MarineReconstructPlace { player, .. }
            | Self::MarineSponsorPets { player, .. }
            | Self::AbPouch { player, .. }
            | Self::Sell { player }
            | Self::MapStoreCard { player }
            | Self::MapContinentArrival { player, .. }
            | Self::MapContinentReward { player, .. }
            | Self::MapRescueDigging { player, .. }
            | Self::MapRescueAnimal { player, .. }
            | Self::MapRegionIncome { player, .. } => player,
        }
    }

    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::ActionDraft { .. } => "action_draft",
            Self::DraftRound { .. } => "draft_round",
            Self::SetupKeep { .. } => "setup_keep",
            Self::Turn { .. } => "turn",
            Self::TurnEnd { .. } => "turn_end",
            Self::MultiplierRepeat { .. } => "multiplier_repeat",
            Self::ExtraAction { .. } => "extra_action",
            Self::ExtraEnd { .. } => "extra_end",
            Self::NextTurn { .. } => "next_turn",
            Self::Break { .. } => "break",
            Self::FinalScoring { .. } => "final_scoring",
            Self::TokenBreakOrder { .. } => "token",
            Self::BreakIncomeEntry { .. } => "break_income_entry",
            Self::Upgrade { .. } => "upgrade",
            Self::UpgradeOrWorker { .. } => "upgrade_or_worker",
            Self::ConservationTile { .. } => "conservation_tile",
            Self::ContinueReputation { .. } => "continue_reputation",
            Self::TakeCard { .. } => "take_card",
            Self::Clever { .. } => "clever",
            Self::FreeBuild { .. } => "free_build",
            Self::PlaceMultiplier { .. } => "place_multiplier",
            Self::GainPartnerZoo { .. } => "gain_partner_zoo",
            Self::GainUniversity { .. } => "gain_university",
            Self::DiscardFinal { .. } => "discard_final",
            Self::DiscardHand { .. } => "discard_hand",
            Self::MarineDevRewards { .. } => "marine_dev_rewards",
            Self::MarineMapReward { .. } => "marine_map_reward",
            Self::MarineEffectItem { .. } => "marine_effect_item",
            Self::MarineReefOrder { .. } => "marine_reef_order",
            Self::MarineReefGroup { .. } => "marine_reef_group",
            Self::ActBuild { .. } => "act_build",
            Self::BuildContinue { .. } => "build_continue",
            Self::ActCards { .. } => "act_cards",
            Self::CardsVariantClever { .. } => "cards_variant_clever",
            Self::ActAssociation { .. } => "act_association",
            Self::MarineAssociationSurplus { .. } => "marine_association_surplus",
            Self::MarineProjectRewardOrder { .. } => "marine_project_reward_order",
            Self::MarineProjectCube { .. } => "marine_project_cube",
            Self::MarineProjectRewards { .. } => "marine_project_rewards",
            Self::MarineProjectEffect { .. } => "marine_project_effect",
            Self::AbSnap { .. } => "ab_snap",
            Self::AbHunter { .. } => "ab_hunter",
            Self::AbSun { .. } => "ab_sun",
            Self::MarineDigging { .. } => "marine_digging",
            Self::MarineTakeInRange { .. } => "marine_take_in_range",
            Self::MarineReturnWorker { .. } => "marine_return_worker",
            Self::MarineAdapt { .. } => "marine_adapt",
            Self::MarineUniversitySearch { .. } => "marine_university_search",
            Self::MarineMark { .. } => "marine_mark",
            Self::Archaeologist { .. } => "archaeologist",
            Self::ArchaeologistBonus { .. } => "archaeologist_bonus",
            Self::PaidSponsor { .. } => "paid_sponsor",
            Self::ActAnimals { .. } => "act_animals",
            Self::MarineAnimalContinue { .. } => "marine_animal_continue",
            Self::MarineAnimalsReputation { .. } => "marine_animals_reputation",
            Self::MoveAquarium { .. } => "move_aquarium",
            Self::MoveAnimals { .. } => "move_animals",
            Self::AbDig { .. } => "ab_dig",
            Self::WazaKind { .. } => "waza_kind",
            Self::OkapiStable { .. } => "okapi_stable",
            Self::MarineHunterOffer { .. } => "marine_hunter_offer",
            Self::MarineHunterProof { .. } => "marine_hunter_proof",
            Self::MarineTrade { .. } => "marine_trade",
            Self::MarineSharkAttack { .. } => "marine_shark_attack",
            Self::MarineSawing { .. } => "marine_sawing",
            Self::MarineGlide { .. } => "marine_glide",
            Self::MarineGlideReward { .. } => "marine_glide_reward",
            Self::MarinePouch { .. } => "marine_pouch",
            Self::MarineScuba { .. } => "marine_scuba",
            Self::MarineSymbiosis { .. } => "marine_symbiosis",
            Self::AbPick { .. } => "ab_pick",
            Self::AbResist { .. } => "ab_resist",
            Self::AbProject { .. } => "ab_project",
            Self::AbBoost { .. } => "ab_boost",
            Self::AbPilferPick { .. } => "ab_pilfer_pick",
            Self::AbPilfer { .. } => "ab_pilfer",
            Self::MarinePilferConservation { .. } => "marine_pilfer_conservation",
            Self::AbHypnosisPick { .. } => "ab_hypnosis_pick",
            Self::MarineHypnosisExecute { .. } => "marine_hypnosis_execute",
            Self::ActSponsors { .. } => "act_sponsors",
            Self::SponsorsContinue { .. } => "sponsors_continue",
            Self::SponsorsMode { .. } => "sponsors_mode",
            Self::SponsorsExtraBefore { .. } => "sponsors_extra_before",
            Self::SponsorsExtraAfter { .. } => "sponsors_extra_after",
            Self::SponsorsMain { .. } => "sponsors_main",
            Self::SponsorsIncomeEnd { .. } => "sponsors_income_end",
            Self::SponsorBuilding { .. } => "sponsor_building",
            Self::MarineSponsorWaza { .. } => "marine_sponsor_waza",
            Self::MarineSponsorDonate { .. } => "marine_sponsor_donate",
            Self::MarineSponsorPavilions { .. } => "marine_sponsor_pavilions",
            Self::MarineSponsorExpedition { .. } => "marine_sponsor_expedition",
            Self::MarineSponsorExpand { .. } => "marine_sponsor_expand",
            Self::MarineReconstructLift { .. } => "marine_reconstruct_lift",
            Self::MarineReconstructPlace { .. } => "marine_reconstruct_place",
            Self::MarineSponsorPets { .. } => "marine_sponsor_pets",
            Self::AbPouch { .. } => "ab_pouch",
            Self::Sell { .. } => "sell",
            Self::MapStoreCard { .. } => "map_store_card",
            Self::MapContinentArrival { .. } => "map_continent_arrival",
            Self::MapContinentReward { .. } => "map_continent_reward",
            Self::MapRescueDigging { .. } => "map_rescue_digging",
            Self::MapRescueAnimal { .. } => "map_rescue_animal",
            Self::MapRegionIncome { .. } => "map_region_income",
        }
    }

    pub const fn is_auto(&self) -> bool {
        matches!(
            self,
            Self::DraftRound { .. }
                | Self::TurnEnd { .. }
                | Self::ExtraEnd { .. }
                | Self::NextTurn { .. }
                | Self::Break { .. }
                | Self::FinalScoring { .. }
                | Self::BreakIncomeEntry { .. }
                | Self::ContinueReputation { .. }
                | Self::MarineDevRewards { .. }
                | Self::MarineMapReward { .. }
                | Self::MarineEffectItem { .. }
                | Self::MarineReefGroup { .. }
                | Self::BuildContinue { .. }
                | Self::MarineAssociationSurplus { .. }
                | Self::MarineProjectCube { .. }
                | Self::MarineProjectRewards { .. }
                | Self::MarineProjectEffect { .. }
                | Self::MapContinentArrival { .. }
                | Self::MapRegionIncome { .. }
                | Self::Archaeologist { .. }
                | Self::MarineAnimalContinue { .. }
                | Self::MarineHunterOffer { .. }
                | Self::MarinePilferConservation { .. }
                | Self::MarineHypnosisExecute { .. }
                | Self::SponsorsContinue { .. }
                | Self::SponsorsMain { .. }
                | Self::SponsorsIncomeEnd { .. }
                | Self::MarineSponsorPavilions { .. }
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BuildVerb {
    Build,
    Engineer,
    BuildExtra,
    Place,
}

impl BuildVerb {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Engineer => "engineer",
            Self::BuildExtra => "build_extra",
            Self::Place => "place",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProjectVerb {
    Support,
    PlayProject,
    PlayProjectDisplay,
    Release,
    PlayRelease,
    PlayReleaseDisplay,
}

impl ProjectVerb {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Support => "support",
            Self::PlayProject => "play_project",
            Self::PlayProjectDisplay => "play_project_display",
            Self::Release => "release",
            Self::PlayRelease => "play_release",
            Self::PlayReleaseDisplay => "play_release_display",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProjectTarget {
    Card(CardId),
    Folder(u8),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProjectPayment {
    BreedingToken(CardId),
    TrackTile,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReleaseChoice {
    pub animal: CardId,
    pub ordinary: Option<BldgId>,
    pub alloc: SmallVec<[(BldgId, u8); 3]>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnimalPlayVerb {
    Play,
    PlayDisplay,
    AquariumPlay,
    AquariumPlayDisplay,
}

impl AnimalPlayVerb {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Play => "play",
            Self::PlayDisplay => "play_display",
            Self::AquariumPlay => "aquarium_play",
            Self::AquariumPlayDisplay => "aquarium_play_display",
        }
    }

    pub const fn is_display(self) -> bool {
        matches!(self, Self::PlayDisplay | Self::AquariumPlayDisplay)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnimalHousing {
    Building(BldgId),
    Aquarium(SmallVec<[(BldgId, u8); 3]>),
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AnimalModifiers {
    pub camouflage: Option<(CardId, AnimalReq)>,
    pub waiver: Option<AnimalReq>,
    pub ignore_req_tile: bool,
    pub extra_payment: bool,
}

/// Strongly-typed legal decision key matching Python `Option.key` 1:1.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActionKey {
    // Draft & setup
    DraftPick(ActionCardVariant),
    DraftFinal(ActionCardVariant, ActionCardVariant),
    Keep(SmallVec<[CardId; 4]>),
    // Turn & extra actions
    Act {
        action: ActionKind,
        x: i32,
        discard: Option<CardId>,
    },
    XToken(ActionKind),
    UseTrackTile(BonusTile),
    Skip,
    Done,
    Repeat,
    Pay,
    // Build / free build
    Build {
        verb: BuildVerb,
        kind: BuildingKind,
        size: u8,
        cells: u64,
    },
    // Cards / take card / snap
    Deck,
    Display(u8),
    Snap(u8),
    SnapTwo(u8, u8),
    TakeFolder(u8),
    TakeCard(CardId),
    Replenish,
    Clever(ActionKind),
    // Shared choice frames
    Upgrade(ActionKind),
    Worker,
    Money,
    Appeal,
    Tile(BonusTile),
    Multiplier(ActionKind),
    DiscardFinal(CardId),
    Discard(CardId),
    // Association
    AssocReputation {
        extra_workers: u8,
    },
    PartnerZoo {
        continent: Continent,
        extra_workers: u8,
    },
    University {
        uni: University,
        extra_workers: u8,
    },
    HireWorker {
        extra_workers: u8,
    },
    Determination,
    Donate,
    TakeCardInstead,
    ProjectSupport {
        verb: ProjectVerb,
        target: ProjectTarget,
        pos: u8,
        token: i8,
        payments: SmallVec<[ProjectPayment; 3]>,
        release: Option<ReleaseChoice>,
        extra_workers: u8,
    },
    ProjectOrderProject,
    ProjectOrderCube,
    ProjectOrderIdx(usize),
    // Break income ordering
    BreakToken {
        item: BreakIncomeItem,
        idx: usize,
    },
    // Marine & basic abilities
    DiscardDisplay(u8),
    DiscardHand(CardId),
    ReturnWorker(AssocTask),
    Search(Icon),
    Adapt(SmallVec<[CardId; 4]>),
    Reef {
        source: Option<CardId>,
        idx: usize,
    },
    Sell(CardId),
    Harbor(CardId),
    Mark(u8),
    CopyUncoveredBonus(CellId),
    // M1.3: Animals, Relocate, Marine & Ability keys
    AnimalPlay {
        verb: AnimalPlayVerb,
        target: ProjectTarget,
        housing: AnimalHousing,
        modifiers: AnimalModifiers,
    },
    TakeSmall(u8),
    MigrateAquarium {
        animal: CardId,
        source: SmallVec<[(BldgId, u8); 3]>,
        target: SmallVec<[(BldgId, u8); 3]>,
        ordinary: Option<BldgId>,
    },
    Reveal,
    XForMoney,
    MoneyForX,
    SharkAttack(SmallVec<[CardId; 2]>),
    Sawing(u64),
    Glide(SmallVec<[CardId; 3]>),
    Tuck(SmallVec<[CardId; 2]>),
    Reputation,
    Kiosk,
    Copy(CardId, usize),
    Pick(CardId),
    Boost(u8),
    Target(u8),
    Card,
    // Base-game specific keys
    Move(CardId),
    Yes,
    No,
    // M1.4: Sponsors & Marine sponsor keys
    Break,
    SponsorPlay {
        card: CardId,
        discount: bool,
    },
    SponsorPlayDisplay {
        folder: u8,
        discount: bool,
    },
    SponsorMoneyMode,
    SponsorPlayMode,
    XForReputation,
    MoneyForReputation,
    SponsorDiscardMoney(CardId),
    SponsorDiscardCoupon(CardId),
    SponsorDiscardPlay(CardId, CardId),
    SponsorDiscardSnap(CardId, Option<u8>),
    PlaceSponsor(u64),
    WazaKindChoice(WazaKind),
    Dive,
    DiscardPerson(CardId),
    ExpandEnclosure(BldgId, CellId),
    Lift(u64),
    RelocateSelected,
    CancelRelocation,
    RelocateBuilding(BldgId, u64),
    TuckOne(CardId),
    StoreCard(CardId),
    ReturnStored(CardId),
    ClaimContinent(Continent, ContinentReward),
    Rescue(CardId),
}

fn cells_mask_to_json(mask: u64, data: &GameData) -> Value {
    let mut arr = Vec::new();
    let mut m = mask;
    while m != 0 {
        let idx = m.trailing_zeros() as usize;
        m &= m - 1;
        let c = &data.map0().cells[idx];
        arr.push(json!([c.q, c.r]));
    }
    Value::Array(arr)
}

impl ActionKey {
    /// Produces the exact compact ASCII JSON string matching `python/parity/snapshot.py:canonical_key_json`.
    pub fn to_canonical_json(&self, data: &GameData) -> String {
        let v = self.to_json_value(data);
        serde_json::to_string(&v).expect("ActionKey JSON serialization")
    }

    pub fn to_json_value(&self, data: &GameData) -> Value {
        match self {
            Self::DraftPick(v) => json!(["draft", v.as_str()]),
            Self::DraftFinal(a, b) => json!(["draft", a.as_str(), b.as_str()]),
            Self::Keep(cards) => {
                let mut arr = Vec::with_capacity(1 + cards.len());
                arr.push(json!("keep"));
                for &c in cards {
                    arr.push(json!(data.id_str(c)));
                }
                Value::Array(arr)
            }
            Self::Act { action, x, discard } => match discard {
                None => json!(["act", action.as_str(), x]),
                Some(c) => json!(["act", action.as_str(), x, data.id_str(*c)]),
            },
            Self::XToken(a) => json!(["xtoken", a.as_str()]),
            Self::UseTrackTile(t) => json!(["use_track_tile", t.as_str()]),
            Self::Skip => json!(["skip"]),
            Self::Done => json!(["done"]),
            Self::Repeat => json!(["repeat"]),
            Self::Pay => json!(["pay"]),
            Self::Build {
                verb,
                kind,
                size,
                cells,
            } => json!([
                verb.as_str(),
                kind.as_str(),
                size,
                cells_mask_to_json(*cells, data)
            ]),
            Self::Deck => json!(["deck"]),
            Self::Display(i) => json!(["display", i]),
            Self::Snap(i) => json!(["snap", i]),
            Self::SnapTwo(i, j) => json!(["snap_two", i, j]),
            Self::TakeFolder(i) => json!(["take", i]),
            Self::TakeCard(c) => json!(["take", data.id_str(*c)]),
            Self::Replenish => json!(["replenish"]),
            Self::Clever(a) => json!(["clever", a.as_str()]),
            Self::Upgrade(a) => json!(["upgrade", a.as_str()]),
            Self::Worker => json!(["worker"]),
            Self::Money => json!(["money"]),
            Self::Appeal => json!(["appeal"]),
            Self::Tile(t) => json!(["tile", t.as_str()]),
            Self::Multiplier(a) => json!(["multiplier", a.as_str()]),
            Self::DiscardFinal(c) => json!(["discard_final", data.id_str(*c)]),
            Self::Discard(c) => json!(["discard", data.id_str(*c)]),
            Self::AssocReputation { extra_workers } => {
                if *extra_workers == 0 {
                    json!(["reputation"])
                } else {
                    json!(["reputation", "extra_workers", extra_workers])
                }
            }
            Self::PartnerZoo {
                continent,
                extra_workers,
            } => {
                if *extra_workers == 0 {
                    json!(["partner_zoo", continent.as_str()])
                } else {
                    json!([
                        "partner_zoo",
                        continent.as_str(),
                        "extra_workers",
                        extra_workers
                    ])
                }
            }
            Self::University { uni, extra_workers } => {
                if *extra_workers == 0 {
                    json!(["university", uni.as_str()])
                } else {
                    json!(["university", uni.as_str(), "extra_workers", extra_workers])
                }
            }
            Self::HireWorker { extra_workers } => {
                if *extra_workers == 0 {
                    json!(["hire_worker"])
                } else {
                    json!(["hire_worker", "extra_workers", extra_workers])
                }
            }
            Self::Determination => json!(["determination"]),
            Self::Donate => json!(["donate"]),
            Self::TakeCardInstead => json!(["take_card_instead"]),
            Self::ProjectSupport {
                verb,
                target,
                pos,
                token,
                payments,
                release,
                extra_workers,
            } => {
                let mut arr = Vec::with_capacity(8);
                arr.push(json!(verb.as_str()));
                match target {
                    ProjectTarget::Card(c) => arr.push(json!(data.id_str(*c))),
                    ProjectTarget::Folder(f) => arr.push(json!(f)),
                }
                arr.push(json!(pos));
                arr.push(json!(token));
                for p in payments {
                    match p {
                        ProjectPayment::BreedingToken(c) => {
                            arr.push(json!(format!("token:{}", data.id_str(*c))));
                        }
                        ProjectPayment::TrackTile => {
                            arr.push(json!("base_project_requirement_icon_1"));
                        }
                    }
                }
                if let Some(rel) = release {
                    arr.push(json!(data.id_str(rel.animal)));
                    if rel.ordinary.is_some() || !rel.alloc.is_empty() {
                        let alloc_v: Vec<Value> = rel
                            .alloc
                            .iter()
                            .map(|&(bid, cnt)| json!([bid, cnt]))
                            .collect();
                        arr.push(json!([rel.ordinary, alloc_v]));
                    }
                }
                if *extra_workers > 0 {
                    arr.push(json!("extra_workers"));
                    arr.push(json!(extra_workers));
                }
                Value::Array(arr)
            }
            Self::ProjectOrderProject => json!(["project"]),
            Self::ProjectOrderCube => json!(["cube"]),
            Self::ProjectOrderIdx(idx) => json!(["project", idx]),
            Self::BreakToken { item, idx } => {
                json!(["token", item.kind_str(), item.key_string(data), idx])
            }
            Self::DiscardDisplay(i) => json!(["discard_display", i]),
            Self::DiscardHand(c) => json!(["discard_hand", data.id_str(*c)]),
            Self::ReturnWorker(t) => json!(["return_worker", t.as_str()]),
            Self::Search(icon) => json!(["search", icon.as_str()]),
            Self::Adapt(cards) => {
                let mut arr = Vec::with_capacity(1 + cards.len());
                arr.push(json!("adapt"));
                for &c in cards {
                    arr.push(json!(data.id_str(c)));
                }
                Value::Array(arr)
            }
            Self::Reef { source, idx } => match source {
                Some(c) => json!(["reef", data.id_str(*c), idx]),
                None => json!(["reef", idx]),
            },
            Self::Sell(c) => json!(["sell", data.id_str(*c)]),
            Self::Harbor(c) => json!(["harbor", data.id_str(*c)]),
            Self::Mark(i) => json!(["mark", i]),
            Self::CopyUncoveredBonus(cell) => {
                let c = &data.map0().cells[cell.index()];
                json!(["copy_uncovered_bonus", [[c.q, c.r]]])
            }
            Self::AnimalPlay {
                verb,
                target,
                housing,
                modifiers,
            } => {
                let mut arr = Vec::with_capacity(9);
                arr.push(json!(verb.as_str()));
                match target {
                    ProjectTarget::Card(c) => arr.push(json!(data.id_str(*c))),
                    ProjectTarget::Folder(f) => arr.push(json!(f)),
                }
                match housing {
                    AnimalHousing::Building(bid) => arr.push(json!(bid)),
                    AnimalHousing::Aquarium(alloc) => {
                        let a: Vec<Value> = alloc.iter().map(|&(b, n)| json!([b, n])).collect();
                        arr.push(Value::Array(a));
                    }
                }
                if let Some((src, req)) = modifiers.camouflage {
                    arr.push(json!(data.id_str(src)));
                    arr.push(json!(req.as_str()));
                }
                if let Some(req) = modifiers.waiver {
                    arr.push(json!("variant_waiver"));
                    arr.push(json!(req.as_str()));
                }
                if modifiers.ignore_req_tile {
                    arr.push(json!("ignore_animal_requirements_3"));
                }
                if modifiers.extra_payment {
                    arr.push(json!("extra_payment"));
                }
                Value::Array(arr)
            }
            Self::TakeSmall(i) => json!(["take_small", i]),
            Self::MigrateAquarium {
                animal,
                source,
                target,
                ordinary,
            } => {
                let src_v: Vec<Value> = source.iter().map(|&(b, n)| json!([b, n])).collect();
                let tgt_v: Vec<Value> = target.iter().map(|&(b, n)| json!([b, n])).collect();
                let mut arr = vec![
                    json!("migrate_aquarium"),
                    json!(data.id_str(*animal)),
                    Value::Array(src_v),
                    Value::Array(tgt_v),
                ];
                if let Some(ord) = ordinary {
                    arr.push(json!(ord));
                }
                Value::Array(arr)
            }
            Self::Reveal => json!(["reveal"]),
            Self::XForMoney => json!(["x_for_money"]),
            Self::MoneyForX => json!(["money_for_x"]),
            Self::SharkAttack(cards) => {
                let mut arr = Vec::with_capacity(1 + cards.len());
                arr.push(json!("shark_attack"));
                for &c in cards {
                    arr.push(json!(data.id_str(c)));
                }
                Value::Array(arr)
            }
            Self::Sawing(mask) => json!(["sawing", cells_mask_to_json(*mask, data)]),
            Self::Glide(cards) => {
                let mut arr = Vec::with_capacity(1 + cards.len());
                arr.push(json!("glide"));
                for &c in cards {
                    arr.push(json!(data.id_str(c)));
                }
                Value::Array(arr)
            }
            Self::Tuck(cards) => {
                let mut arr = Vec::with_capacity(1 + cards.len());
                arr.push(json!("tuck"));
                for &c in cards {
                    arr.push(json!(data.id_str(c)));
                }
                Value::Array(arr)
            }
            Self::Reputation => json!(["reputation"]),
            Self::Kiosk => json!(["kiosk"]),
            Self::Copy(cid, idx) => json!(["copy", data.id_str(*cid), idx]),
            Self::Pick(cid) => json!(["pick", data.id_str(*cid)]),
            Self::Boost(slot) => json!(["boost", slot]),
            Self::Target(q) => json!(["target", q]),
            Self::Card => json!(["card"]),
            Self::Move(c) => json!(["move", data.id_str(*c)]),
            Self::Yes => json!(["yes"]),
            Self::No => json!(["no"]),
            Self::Break => json!(["break"]),
            Self::SponsorPlay { card, discount } => {
                if *discount {
                    json!(["play", data.id_str(*card), "sponsor_discount"])
                } else {
                    json!(["play", data.id_str(*card)])
                }
            }
            Self::SponsorPlayDisplay { folder, discount } => {
                if *discount {
                    json!(["play_display", folder, "sponsor_discount"])
                } else {
                    json!(["play_display", folder])
                }
            }
            Self::SponsorMoneyMode => json!(["sponsor_money_mode"]),
            Self::SponsorPlayMode => json!(["sponsor_play_mode"]),
            Self::XForReputation => json!(["x_for_reputation"]),
            Self::MoneyForReputation => json!(["money_for_reputation"]),
            Self::SponsorDiscardMoney(c) => json!(["sponsor_discard_money", data.id_str(*c)]),
            Self::SponsorDiscardCoupon(c) => json!(["sponsor_discard_coupon", data.id_str(*c)]),
            Self::SponsorDiscardPlay(d, c) => {
                json!(["sponsor_discard_play", data.id_str(*d), data.id_str(*c)])
            }
            Self::SponsorDiscardSnap(d, folder) => match folder {
                Some(f) => json!(["sponsor_discard_snap", data.id_str(*d), f]),
                None => json!(["sponsor_discard_snap", data.id_str(*d)]),
            },
            Self::PlaceSponsor(mask) => json!(["place", cells_mask_to_json(*mask, data)]),
            Self::WazaKindChoice(w) => json!(["kind", w.as_str()]),
            Self::Dive => json!(["dive"]),
            Self::DiscardPerson(c) => json!(["discard_person", data.id_str(*c)]),
            Self::ExpandEnclosure(bid, cell) => {
                let c = &data.map0().cells[cell.index()];
                json!(["expand_enclosure", bid, [[c.q, c.r]]])
            }
            Self::Lift(mask) => json!(["lift", cells_mask_to_json(*mask, data)]),
            Self::RelocateSelected => json!(["relocate_selected"]),
            Self::CancelRelocation => json!(["cancel_relocation"]),
            Self::RelocateBuilding(bid, mask) => {
                json!(["relocate_building", bid, cells_mask_to_json(*mask, data)])
            }
            Self::TuckOne(c) => json!(["tuck", data.id_str(*c)]),
            Self::StoreCard(c) => json!(["store_card", data.id_str(*c)]),
            Self::ReturnStored(c) => json!(["return_stored", data.id_str(*c)]),
            Self::ClaimContinent(cont, rew) => json!(["claim_continent", cont.as_str(), rew.as_str()]),
            Self::Rescue(c) => json!(["rescue", data.id_str(*c)]),
        }
    }
}

impl ActionKey {
    /// Returns true iff this option's canonical key mentions `cid` (for Map 4a `_harbor_leaves_options`).
    pub fn mentions_card(&self, cid: CardId) -> bool {
        match self {
            Self::Keep(v) => v.contains(&cid),
            Self::Act { discard, .. } => *discard == Some(cid),
            Self::TakeCard(c)
            | Self::DiscardFinal(c)
            | Self::Discard(c)
            | Self::DiscardHand(c)
            | Self::Sell(c)
            | Self::Harbor(c)
            | Self::Pick(c)
            | Self::DiscardPerson(c)
            | Self::TuckOne(c)
            | Self::StoreCard(c)
            | Self::ReturnStored(c)
            | Self::Rescue(c)
            | Self::Move(c) => *c == cid,
            Self::ProjectSupport {
                target,
                payments,
                release,
                ..
            } => {
                matches!(*target, ProjectTarget::Card(c) if c == cid)
                    || payments
                        .iter()
                        .any(|p| matches!(*p, ProjectPayment::BreedingToken(c) if c == cid))
                    || release.as_ref().is_some_and(|r| r.animal == cid)
            }
            Self::Adapt(v) => v.contains(&cid),
            Self::Reef { source, .. } => *source == Some(cid),
            Self::AnimalPlay {
                target, modifiers, ..
            } => {
                matches!(*target, ProjectTarget::Card(c) if c == cid)
                    || modifiers.camouflage.is_some_and(|(c, _)| c == cid)
            }
            Self::MigrateAquarium { animal, .. } => *animal == cid,
            Self::SharkAttack(v) => v.contains(&cid),
            Self::Glide(v) => v.contains(&cid),
            Self::Tuck(v) => v.contains(&cid),
            Self::Copy(c, _) => *c == cid,
            Self::SponsorPlay { card, .. } => *card == cid,
            Self::SponsorDiscardMoney(c) | Self::SponsorDiscardCoupon(c) => *c == cid,
            Self::SponsorDiscardPlay(c1, c2) => *c1 == cid || *c2 == cid,
            Self::SponsorDiscardSnap(c, _) => *c == cid,
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameConfig {
    pub n_players: u8,
    pub ruleset: Ruleset,
    pub marine_draft: bool,
    pub peaceful: bool,
    pub promo_packs: u8,
    pub seat_maps: SmallVec<[MapId; MAX_PLAYERS]>,
    pub merge_effect_choices: bool,
}

impl GameConfig {
    pub fn with_seat_maps_slice(
        n_players: u8,
        ruleset: Ruleset,
        marine_draft: bool,
        peaceful: bool,
        promo_packs: u8,
        maps: &[MapId],
    ) -> Self {
        let mut seat_maps = SmallVec::new();
        seat_maps.extend_from_slice(maps);
        Self {
            n_players,
            ruleset,
            marine_draft,
            peaceful,
            promo_packs,
            seat_maps,
            merge_effect_choices: false,
        }
    }
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            n_players: 2,
            ruleset: Ruleset::Marine,
            marine_draft: true,
            peaceful: false,
            promo_packs: PROMO_ALL,
            seat_maps: smallvec::smallvec![MapId::Map0, MapId::Map0],
            merge_effect_choices: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub ruleset: Ruleset,
    pub draft_enabled: bool,
    pub peaceful: bool,
    pub promo_packs: u8,
    pub seat_maps: SmallVec<[MapId; MAX_PLAYERS]>,
    pub players: SmallVec<[Player; MAX_PLAYERS]>,
    pub rng: GameRng,
    pub current: u8,
    pub deck: Vec<CardId>,
    pub discard: Vec<CardId>,
    pub display: [Option<CardId>; T::DISPLAY_SIZE],
    pub display_marks: SmallVec<[(CardId, u8); T::DISPLAY_SIZE]>,
    pub final_deck: Vec<CardId>,
    pub final_discard: Vec<CardId>,
    pub break_pos: i32,
    pub break_by: Option<u8>,
    pub base_projects: SmallVec<[CardId; 4]>,
    pub base_project_deck: SmallVec<[CardId; 12]>,
    pub borrowed: Option<(ActionKind, bool, u8)>,
    pub projects: SmallVec<[CardId; 4]>,
    pub project_tokens: SmallVec<[(CardId, [Option<ProjectSlotOwner>; 3]); 8]>,
    pub donations: usize,
    /// Bitmask of `Continent::bit()`.
    pub partner_zoos_available: u8,
    /// Bitmask of `University::bit()` (base 3 universities).
    pub universities_available: u16,
    pub animal_university_taken: bool,
    pub bonus_tiles_5: SmallVec<[BonusTile; 2]>,
    pub bonus_tiles_8: SmallVec<[BonusTile; 2]>,
    pub bonus_tiles_15: SmallVec<[BonusTile; 1]>,
    pub final_card_discarded: bool,
    pub end_by: Option<u8>,
    pub final_turns: Option<i32>,
    pub over: bool,
    pub scores: Option<SmallVec<[i32; MAX_PLAYERS]>>,
    pub action_draft: Option<ActionDraftState>,
    pub merge_effect_choices: bool,
    pub turn: Option<TurnContext>,
    pub turn_flags: TurnFlags,
    pub stack: Vec<Frame>,
    /// Transient collector active only inside `with_marine_collector` blocks (never persists across `step`).
    pub marine_collector: Option<(u8, Vec<MarineEffectItem>)>,
    /// Venom lookahead probe flags (used in M1.3).
    pub probing_venom: bool,
    pub probe_venom_unpaid: bool,
    /// Monotonic counter incremented on any hidden-info-revealing transition (`CB-4`).
    pub hidden_reveal_epoch: u64,
}

impl GameState {
    #[inline]
    pub fn n_players(&self) -> usize {
        self.players.len()
    }

    #[inline]
    pub fn is_marine(&self) -> bool {
        self.ruleset == Ruleset::Marine
    }

    #[inline]
    pub fn scores_2p(&self) -> Option<[i32; 2]> {
        self.scores.as_ref().map(|s| [s[0], s[1]])
    }

    #[inline]
    pub fn seat_maps_2p(&self) -> [MapId; 2] {
        [self.seat_maps[0], self.seat_maps[1]]
    }

    #[inline]
    pub fn map_id_for(&self, seat: u8) -> MapId {
        self.seat_maps[seat as usize]
    }

    #[inline]
    pub fn push(&mut self, frame: Frame) {
        self.stack.push(frame);
    }

    pub fn project_tokens_of(&self, pid: CardId) -> [Option<ProjectSlotOwner>; 3] {
        for &(cid, slots) in &self.project_tokens {
            if cid == pid {
                return slots;
            }
        }
        [None; 3]
    }

    pub fn set_project_token(&mut self, pid: CardId, pos: u8, owner: ProjectSlotOwner) {
        let idx = (pos - 1) as usize;
        for (cid, slots) in &mut self.project_tokens {
            if *cid == pid {
                slots[idx] = Some(owner);
                return;
            }
        }
        let mut slots = [None; 3];
        slots[idx] = Some(owner);
        self.project_tokens.push((pid, slots));
    }

    pub fn init_project_tokens(&mut self, pid: CardId) {
        if !self.project_tokens.iter().any(|&(cid, _)| cid == pid) {
            self.project_tokens.push((pid, [None; 3]));
        }
    }

    pub fn remove_project_tokens(&mut self, pid: CardId) {
        if let Some(pos) = self.project_tokens.iter().position(|&(cid, _)| cid == pid) {
            self.project_tokens.remove(pos);
        }
    }

    pub fn display_mark_of(&self, cid: CardId) -> Option<u8> {
        self.display_marks
            .iter()
            .find(|&&(k, _)| k == cid)
            .map(|&(_, s)| s)
    }

    pub fn pop_display_mark(&mut self, cid: CardId) -> Option<u8> {
        if let Some(pos) = self.display_marks.iter().position(|&(k, _)| k == cid) {
            Some(self.display_marks.remove(pos).1)
        } else {
            None
        }
    }

    pub fn set_display_mark(&mut self, cid: CardId, seat: u8) {
        for (k, s) in &mut self.display_marks {
            if *k == cid {
                *s = seat;
                return;
            }
        }
        self.display_marks.push((cid, seat));
    }

    pub fn bonus_tiles_slice(&self, space: i32) -> &[BonusTile] {
        match space {
            5 => &self.bonus_tiles_5,
            8 => &self.bonus_tiles_8,
            15 => &self.bonus_tiles_15,
            _ => &[],
        }
    }

    pub fn remove_bonus_tile(&mut self, space: i32, tile: BonusTile) {
        match space {
            5 => {
                if let Some(pos) = self.bonus_tiles_5.iter().position(|&t| t == tile) {
                    self.bonus_tiles_5.remove(pos);
                }
            }
            8 => {
                if let Some(pos) = self.bonus_tiles_8.iter().position(|&t| t == tile) {
                    self.bonus_tiles_8.remove(pos);
                }
            }
            15 => {
                if let Some(pos) = self.bonus_tiles_15.iter().position(|&t| t == tile) {
                    self.bonus_tiles_15.remove(pos);
                }
            }
            _ => {}
        }
    }

    /// Exact full-field JSON snapshot matching `python/parity/snapshot.py:extract_state_snapshot`.
    pub fn to_snapshot_json(&self, data: &GameData) -> Value {
        let action_draft = match &self.action_draft {
            None => Value::Null,
            Some(ad) => json!({
                "round": ad.round,
                "packets": ad.packets.iter().map(|pkt| pkt.iter().map(|v| v.as_str()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "pool": ad.pool.iter().map(|v| v.as_str()).collect::<Vec<_>>(),
                "kept": ad.kept.iter().map(|k| k.iter().map(|v| v.as_str()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "required": ad.required.iter().map(|r| r.map(|v| v.as_str())).collect::<Vec<_>>(),
                "final": ad.final_picks.iter().map(|f| f.map(|pair| vec![pair[0].as_str(), pair[1].as_str()])).collect::<Vec<_>>(),
                "submitted": ad.submitted.to_vec(),
            }),
        };

        let mut dm_sorted = self.display_marks.clone();
        dm_sorted.sort_by_key(|&(cid, _)| data.lex_rank(cid));
        let mut display_marks = Map::new();
        for (cid, seat) in dm_sorted {
            display_marks.insert(data.id_str(cid).to_string(), json!(seat));
        }

        let mut pt_sorted = self.project_tokens.clone();
        pt_sorted.sort_by_key(|&(cid, _)| data.lex_rank(cid));
        let mut project_tokens = Map::new();
        for (cid, slots) in pt_sorted {
            let mut slot_map = Map::new();
            for (i, slot) in slots.iter().enumerate() {
                if let Some(owner) = slot {
                    let v = match owner {
                        ProjectSlotOwner::Player(p) => json!(p),
                        ProjectSlotOwner::Blocked => json!("blocked"),
                    };
                    slot_map.insert((i + 1).to_string(), v);
                }
            }
            project_tokens.insert(data.id_str(cid).to_string(), Value::Object(slot_map));
        }

        let partner_zoos_available: Vec<&str> = Continent::ALL
            .iter()
            .copied()
            .filter(|&c| (self.partner_zoos_available & c.bit()) != 0)
            .map(Continent::as_str)
            .collect();

        let universities_available: Vec<&str> = University::BASE
            .iter()
            .copied()
            .filter(|&u| (self.universities_available & u.bit()) != 0)
            .map(University::as_str)
            .collect();

        let mut bonus_tiles = Map::new();
        bonus_tiles.insert(
            "5".to_string(),
            json!(self
                .bonus_tiles_5
                .iter()
                .map(|t| t.as_str())
                .collect::<Vec<_>>()),
        );
        bonus_tiles.insert(
            "8".to_string(),
            json!(self
                .bonus_tiles_8
                .iter()
                .map(|t| t.as_str())
                .collect::<Vec<_>>()),
        );
        if self.is_marine() {
            bonus_tiles.insert(
                "15".to_string(),
                json!(self
                    .bonus_tiles_15
                    .iter()
                    .map(|t| t.as_str())
                    .collect::<Vec<_>>()),
            );
        }

        let borrowed = match self.borrowed {
            None => Value::Null,
            Some((a, up, var)) => json!([a.as_str(), up, var]),
        };

        let stack_top = self
            .stack
            .last()
            .map(|f| json!({"kind": f.kind_str(), "player": f.player()}));

        json!({
            "over": self.over,
            "scores": self.scores.as_ref().map(|s| s.to_vec()),
            "current": self.current,
            "break_pos": self.break_pos,
            "break_by": self.break_by,
            "end_by": self.end_by,
            "final_turns": self.final_turns,
            "final_card_discarded": self.final_card_discarded,
            "donations": self.donations,
            "deck": self.deck.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "discard": self.discard.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "display": self.display.iter().map(|opt| opt.map(|c| data.id_str(c))).collect::<Vec<_>>(),
            "display_marks": display_marks,
            "final_deck": self.final_deck.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "final_discard": self.final_discard.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "base_projects": self.base_projects.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "base_project_deck": self.base_project_deck.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "projects": self.projects.iter().map(|&c| data.id_str(c)).collect::<Vec<_>>(),
            "project_tokens": project_tokens,
            "partner_zoos_available": partner_zoos_available,
            "universities_available": universities_available,
            "animal_university_taken": self.animal_university_taken,
            "bonus_tiles": bonus_tiles,
            "borrowed": borrowed,
            "action_draft": action_draft,
            "stack_depth": self.stack.len(),
            "stack_top": stack_top,
            "players": self.players.iter().map(|pl| pl.to_snapshot_json(data)).collect::<Vec<_>>(),
        })
    }
}
