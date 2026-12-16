//! High-throughput pure-Rust Vectorized PPO Environment (`PpoVecEnv`) targeting
//! `>= 200k-500k dec/s` CPU `step + v18/packed encode` with zero per-step buffer allocation,
//! single-barrier fused Rayon execution, exact multi-frame `turn_gae` metadata,
//! `MAX_DECISIONS` truncation safety, `episode_id`-tagged `VsOpponent` delayed terminals,
//! idempotent `BufferTooSmall` retry safety, and full behavioral audit statistics.

use crate::eval_match::AuditSeatStats;
use arknova_core::data::GameData;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId};
use arknova_core::public_events::{self, PublicEvent};
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{
    encode_batch_packed_into, EncodeConfig, PackedOptionBuffers, PackedStateBuffers,
};
use rayon::prelude::*;

/// Per-slot policy control mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotMode {
    /// Both Seat 0 and Seat 1 are controlled by the learner (`policy_id = 0`).
    SelfPlay,
    /// `learner_seat` (`0` or `1`) is controlled by learner (`0`); opponent seat uses `opp_id >= 1`.
    VsOpponent { learner_seat: u8, opp_id: u8 },
}

/// Configuration for `PpoVecEnv`.
#[derive(Clone, Debug)]
pub struct PpoEnvConfig {
    pub n_envs: usize,
    pub base_seed: u64,
    pub num_threads: usize,
    pub v18_housing: bool,
    pub privileged: bool,
    pub pool_fraction: f32,
    pub max_decisions: u32,
    pub use_py_rng: bool,
    pub map_pool: Vec<MapId>,
    pub map_weights: Vec<f32>,
    pub opp_map_pool: Vec<MapId>,
    pub opp_map_weights: Vec<f32>,
    pub asym_selfplay_prob: f32,
    /// Opt-in Track #4 realized break-income & development-potential auxiliary target capture.
    /// Default `false` -> zero overhead on standard runs.
    pub collect_inc_aux: bool,
}

impl Default for PpoEnvConfig {
    fn default() -> Self {
        Self {
            n_envs: 1024,
            base_seed: 2026120900,
            num_threads: 8,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: vec![MapId::Map0],
            map_weights: Vec::new(),
            opp_map_pool: Vec::new(),
            opp_map_weights: Vec::new(),
            asym_selfplay_prob: 0.0,
            collect_inc_aux: false,
        }
    }
}

/// Dense game-end auxiliary supervision targets indexed by seat `[seat0, seat1]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalAuxTargets {
    pub final_vp: [i16; 2],
    pub final_appeal: [i16; 2],
    pub final_cons: [i16; 2],
    pub total_turns: u16,
    pub upgrades_mask: [u8; 2],
    pub base_proj_mask: [u8; 2],
}

/// Break resolution occurring during an opponent's step in a `VsOpponent` slot (when `collect_inc_aux=true`).
#[derive(Copy, Clone, Debug)]
pub struct OppBreakEvent {
    pub slot_id: i32,
    pub episode_id: u64,
    pub break_occ: u8,
    pub break_inc: [f32; 2],
}

/// Delayed terminal attribution emitted when an opponent move ends (or truncates) a `VsOpponent`
/// game after the learner has an open decision in that episode.
#[derive(Clone, Debug)]
pub struct DelayedTerminal {
    pub slot_id: i32,
    pub episode_id: u64,
    pub learner_seat: u8,
    pub outcome_learner: f32,
    pub vp_margin_learner: f32,
    pub truncated: u8,
    pub final_aux: Option<FinalAuxTargets>,
}

/// Behavioral health audit snapshot for one completed (or truncated) episode.
#[derive(Clone, Debug)]
pub struct PpoAuditGame {
    pub seed: u64,
    pub map_id: MapId,
    pub opp_map_id: MapId,
    pub episode_id: u64,
    pub is_selfplay: bool,
    pub learner_seat: u8,
    pub opp_id: u8,
    pub scores: [i32; 2],
    pub winners: Vec<u8>,
    pub decisions: u32,
    pub truncated: bool,
    pub seats: [AuditSeatStats; 2],
}

/// Cumulative runtime counters for honest throughput & health tracking.
#[derive(Copy, Clone, Debug, Default)]
pub struct PpoStats {
    pub total_decisions: u64,
    pub total_learner_decisions: u64,
    pub total_opp_decisions: u64,
    pub total_games: u64,
    pub truncated_games: u64,
    pub pending_audits: usize,
}

/// Metadata returned by `encode_initial_into`.
#[derive(Clone, Debug)]
pub struct InitialEncodeMeta {
    pub n_l: usize,
    pub m_l: usize,
    pub pack_l: usize,
    pub n_o: usize,
    pub m_o: usize,
    pub pack_o: usize,
    pub learner_slots: Vec<i32>,
    pub opp_slots: Vec<i32>,
    pub actor: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
    pub boot_cur_stats: Option<Vec<i16>>,
    pub boot_in_break_phase2: Option<Vec<u8>>,
}

/// Metadata returned by `encode_all_for_bootstrap_into` (state-only, skips options).
#[derive(Clone, Debug)]
pub struct BootstrapMeta {
    pub n_envs: usize,
    pub pack_len: usize,
    pub actor: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
    pub boot_cur_stats: Option<Vec<i16>>,
    pub boot_in_break_phase2: Option<Vec<u8>>,
}

/// Step outcome metadata + newly encoded batch metadata returned by `step_and_encode_*`.
#[derive(Clone, Debug)]
pub struct StepMeta {
    // Outcomes of the `prev_n_l` learner actions that were just stepped:
    pub prev_slots: Vec<i32>,
    pub prev_actor: Vec<u8>,
    pub prev_episode_id: Vec<u64>,
    pub done: Vec<u8>,
    pub truncated: Vec<u8>,
    pub outcome_actor: Vec<f32>,
    pub vp_margin_actor: Vec<f32>,
    /// Sparse list of `(local_learner_idx, FinalAuxTargets)` strictly for `done == 1` entries.
    pub final_aux: Vec<(usize, FinalAuxTargets)>,
    /// Delayed terminals from opponent-ended `VsOpponent` games.
    pub delayed_terminals: Vec<DelayedTerminal>,
    pub step_break_occ: Option<Vec<u8>>,
    pub step_break_inc: Option<Vec<f32>>,
    pub step_cur_stats: Option<Vec<i16>>,
    pub opp_break_events: Vec<OppBreakEvent>,
    // Newly encoded batch info (`next` state metadata):
    pub n_l: usize,
    pub m_l: usize,
    pub pack_l: usize,
    pub n_o: usize,
    pub m_o: usize,
    pub pack_o: usize,
    pub learner_slots: Vec<i32>,
    pub opp_slots: Vec<i32>,
    pub next_actor: Vec<u8>,
    pub next_is_turn: Vec<u8>,
    pub next_crossed_opp_turn: Vec<u8>,
    pub next_episode_id: Vec<u64>,
    pub next_turn_number: Vec<i16>,
    pub next_boot_cur_stats: Option<Vec<i16>>,
    pub next_boot_in_break_phase2: Option<Vec<u8>>,
}

/// Structured error type for clean Python exception mapping (`PyValueError` vs `PyBufferError`).
#[derive(Clone, Debug)]
pub enum PpoError {
    InvalidAction(String),
    BufferTooSmall(String),
    InvalidState(String),
}

impl std::fmt::Display for PpoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAction(s) | Self::BufferTooSmall(s) | Self::InvalidState(s) => {
                f.write_str(s)
            }
        }
    }
}

impl std::error::Error for PpoError {}

const MAX_AUDITS_PER_SLOT: usize = 64;

#[inline]
fn is_turn_frame(state: &GameState) -> u8 {
    u8::from(matches!(state.stack.last(), Some(Frame::Turn { .. })))
}

#[inline]
fn total_turn_number(state: &GameState) -> i16 {
    (state.players[0].turns_taken + state.players[1].turns_taken) as i16
}

#[inline]
fn cur_stats_i16(state: &GameState) -> [i16; 6] {
    let p0 = &state.players[0];
    let p1 = &state.players[1];
    [
        p0.appeal as i16,
        p1.appeal as i16,
        p0.conservation as i16,
        p1.conservation as i16,
        p0.victory_points() as i16,
        p1.victory_points() as i16,
    ]
}

struct ForcedTrace {
    options: Vec<ActionKey>,
    crossed_opp_turn: bool,
}

/// Auto-advance forced 1-option frames while tracking whether any opponent frame was crossed.
fn advance_forced_tracked(state: &mut GameState, prev_actor: u8, data: &GameData) -> ForcedTrace {
    let mut crossed_opp_turn = false;
    while !state.over {
        let cur_actor = engine::to_move(state);
        if cur_actor != prev_actor {
            crossed_opp_turn = true;
        }
        let opts = engine::legal_options(state, data);
        if opts.len() != 1 {
            return ForcedTrace {
                options: opts,
                crossed_opp_turn,
            };
        }
        engine::step_trusted(state, &opts[0], data);
    }
    ForcedTrace {
        options: Vec::new(),
        crossed_opp_turn,
    }
}

fn extract_final_aux(state: &GameState) -> FinalAuxTargets {
    let scores = state.scores.unwrap_or_else(|| {
        [
            state.players[0].victory_points(),
            state.players[1].victory_points(),
        ]
    });
    let mut base_proj_mask = [0u8; 2];
    for (pi, pl) in state.players.iter().enumerate() {
        let mut mask = 0u8;
        for (bi, &bp_cid) in state.base_projects.iter().take(3).enumerate() {
            if pl.support_history.iter().any(|(c, _, _)| *c == bp_cid) {
                mask |= 1u8 << bi;
            }
        }
        base_proj_mask[pi] = mask;
    }
    FinalAuxTargets {
        final_vp: [scores[0] as i16, scores[1] as i16],
        final_appeal: [
            state.players[0].appeal as i16,
            state.players[1].appeal as i16,
        ],
        final_cons: [
            state.players[0].conservation as i16,
            state.players[1].conservation as i16,
        ],
        total_turns: state.players[0].turns_taken + state.players[1].turns_taken,
        upgrades_mask: [state.players[0].upgraded, state.players[1].upgraded],
        base_proj_mask,
    }
}

fn collect_audit_seat(state: &GameState, seat: usize, data: &GameData) -> AuditSeatStats {
    let pl = &state.players[seat];
    let mut enc = [0u16; 5];
    let mut pav = 0u16;
    let mut kiosk = 0u16;
    let mut spec = 0u16;
    for b in &pl.zoo.buildings {
        if b.cells == 0 {
            continue;
        }
        match b.kind {
            BuildingKind::Enclosure => {
                let sz = (b.size.clamp(1, 5) - 1) as usize;
                enc[sz] += 1;
            }
            BuildingKind::Pavilion => pav += 1,
            BuildingKind::Kiosk => kiosk += 1,
            BuildingKind::PettingZoo
            | BuildingKind::ReptileHouse
            | BuildingKind::Aviary
            | BuildingKind::SmallAquarium
            | BuildingKind::LargeAquarium => spec += 1,
            _ => {}
        }
    }
    let mut animals = 0u16;
    let mut sponsors = 0u16;
    for &cid in &pl.zoo_cards {
        match data.card(cid).card_type {
            CardType::Animal => animals += 1,
            CardType::Sponsor => sponsors += 1,
            _ => {}
        }
    }
    AuditSeatStats {
        score: state
            .scores
            .map(|s| s[seat])
            .unwrap_or_else(|| pl.victory_points()),
        turns: pl.turns_taken,
        final_appeal: pl.appeal,
        final_cons: pl.conservation,
        upgrades_mask: pl.upgraded,
        enclosure_sizes: enc,
        pavilion_cnt: pav,
        kiosk_cnt: kiosk,
        special_bldg_cnt: spec,
        animals_played: animals,
        sponsors_played: sponsors,
        projects_supported: pl.support_history.len() as u16,
        first_proj_turn: 0,
        first_upg_turn: 0,
        turn10_appeal: 0,
        turn10_cons: 0,
        break2_turn: 0,
        break2_appeal: 0,
        break2_cons: 0,
    }
}

#[inline]
fn outcome_for_seat(winners: &[u8], seat: u8) -> f32 {
    if winners.contains(&seat) {
        if winners.len() == 1 {
            1.0
        } else {
            0.0
        }
    } else {
        -1.0
    }
}

struct PpoSlot {
    slot_id: usize,
    n_envs: usize,
    episode_id: u64,
    game_seq: u64,
    game_seed: u64,
    mode: SlotMode,
    next_mode: Option<SlotMode>,
    state: GameState,
    options: Vec<ActionKey>,
    game_decisions: u32,
    has_open_learner_step: bool,
    /// True iff opponent acted (explicitly in `VsOpponent` or via forced 1-opt frame) since this
    /// slot's previous learner decision — emitted on the INCOMING next state for exact `turn_gae`!
    crossed_opp_since_learner: bool,
    pre_break_money: Option<[i32; 2]>,
    total_decisions: u64,
    total_learner_decisions: u64,
    total_opp_decisions: u64,
    total_games: u64,
    truncated_games: u64,
    audits: Vec<PpoAuditGame>,
}

struct LearnerStepOut {
    slot_id: i32,
    actor: u8,
    episode_id: u64,
    done: u8,
    truncated: u8,
    outcome_actor: f32,
    vp_margin_actor: f32,
    final_aux: Option<FinalAuxTargets>,
    break_occ: u8,
    break_inc: [f32; 2],
    cur_stats: [i16; 6],
}

enum SlotStepOutcome {
    Learner(LearnerStepOut),
    Opp {
        delayed: Option<DelayedTerminal>,
        opp_break: Option<OppBreakEvent>,
    },
}

impl PpoSlot {
    fn derive_seed(base_seed: u64, slot_id: usize, game_seq: u64) -> u64 {
        base_seed
            .wrapping_add((slot_id as u64).wrapping_mul(1_000_003))
            .wrapping_add(game_seq.wrapping_mul(0xBF58_476D_1CE4_E5B9))
    }

    #[inline]
    fn mix_u64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[inline]
    fn pick_map(slot_id: usize, game_seq: u64, map_pool: &[MapId]) -> MapId {
        if map_pool.is_empty() {
            MapId::Map0
        } else {
            let idx = (slot_id as u64).wrapping_add(game_seq.saturating_sub(1)) as usize;
            map_pool[idx % map_pool.len()]
        }
    }

    #[inline]
    fn pick_weighted_map(
        pool: &[MapId],
        weights: &[f32],
        base_seed: u64,
        slot_id: usize,
        game_seq: u64,
        salt: u64,
    ) -> Option<MapId> {
        if pool.is_empty() || weights.len() != pool.len() {
            return None;
        }
        let total_w: f32 = weights.iter().copied().filter(|w| *w > 0.0).sum();
        if total_w <= 0.0 {
            return None;
        }
        let h = Self::mix_u64(
            base_seed
                ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (game_seq.wrapping_mul(salt)),
        );
        let target = (((h >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))) * total_w;
        let mut acc = 0.0f32;
        let mut picked = *pool.last().unwrap();
        for (&m, &w) in pool.iter().zip(weights.iter()) {
            acc += w.max(0.0);
            if target <= acc {
                picked = m;
                break;
            }
        }
        Some(picked)
    }

    #[inline]
    fn pick_seat_maps(
        slot_id: usize,
        game_seq: u64,
        mode: SlotMode,
        cfg: &PpoEnvConfig,
    ) -> [MapId; 2] {
        let base_map = Self::pick_weighted_map(
            &cfg.map_pool,
            &cfg.map_weights,
            cfg.base_seed,
            slot_id,
            game_seq,
            0x2545_F491_4F6C_DD1D,
        )
        .unwrap_or_else(|| Self::pick_map(slot_id, game_seq, &cfg.map_pool));
        match mode {
            SlotMode::SelfPlay => {
                if cfg.asym_selfplay_prob > 0.0 && cfg.map_pool.len() > 1 {
                    let h1 = Self::mix_u64(
                        cfg.base_seed
                            ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ (game_seq.wrapping_mul(0xD1B5_4A32_D192_ED03)),
                    );
                    let u = ((h1 >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                    if u < cfg.asym_selfplay_prob {
                        if cfg.map_weights.len() == cfg.map_pool.len() {
                            for k in 0u64..8 {
                                if let Some(m1) = Self::pick_weighted_map(
                                    &cfg.map_pool,
                                    &cfg.map_weights,
                                    cfg.base_seed ^ k.wrapping_mul(0x94D0_49BB_1331_11EB),
                                    slot_id,
                                    game_seq,
                                    0xBF58_476D_1CE4_E5B9,
                                ) {
                                    if m1 != base_map {
                                        return [base_map, m1];
                                    }
                                }
                            }
                        }
                        let h2 = Self::mix_u64(h1 ^ 0xA076_1D64_78BD_642F);
                        let n = cfg.map_pool.len();
                        let m0_idx =
                            ((slot_id as u64).wrapping_add(game_seq.saturating_sub(1)) as usize)
                                % n;
                        let off = 1 + ((h2 as usize) % (n - 1));
                        let m1 = cfg.map_pool[(m0_idx + off) % n];
                        return [base_map, m1];
                    }
                }
                [base_map, base_map]
            }
            SlotMode::VsOpponent { learner_seat, .. } => {
                let opp_map = if cfg.opp_map_pool.is_empty() {
                    base_map
                } else {
                    Self::pick_weighted_map(
                        &cfg.opp_map_pool,
                        &cfg.opp_map_weights,
                        cfg.base_seed,
                        slot_id,
                        game_seq,
                        0x517C_C1B7_2722_0A95,
                    )
                    .unwrap_or_else(|| {
                        Self::pick_map(slot_id.wrapping_mul(7) + 3, game_seq, &cfg.opp_map_pool)
                    })
                };
                if learner_seat == 0 {
                    [base_map, opp_map]
                } else {
                    [opp_map, base_map]
                }
            }
        }
    }

    fn new(
        slot_id: usize,
        n_envs: usize,
        mode: SlotMode,
        cfg: &PpoEnvConfig,
        data: &GameData,
    ) -> Self {
        let game_seq = 1u64;
        let game_seed = Self::derive_seed(cfg.base_seed, slot_id, game_seq);
        let seat_maps = Self::pick_seat_maps(slot_id, game_seq, mode, cfg);
        let mut state = engine::new_game_with_seat_maps(game_seed, seat_maps, data, cfg.use_py_rng);
        let actor0 = engine::to_move(&state);
        let tr = advance_forced_tracked(&mut state, actor0, data);
        Self {
            slot_id,
            n_envs,
            episode_id: (slot_id as u64) + 1,
            game_seq,
            game_seed,
            mode,
            next_mode: None,
            state,
            options: tr.options,
            game_decisions: 0,
            has_open_learner_step: false,
            crossed_opp_since_learner: false,
            pre_break_money: None,
            total_decisions: 0,
            total_learner_decisions: 0,
            total_opp_decisions: 0,
            total_games: 0,
            truncated_games: 0,
            audits: Vec::new(),
        }
    }

    #[inline]
    fn active_policy(&self) -> u8 {
        let actor = engine::to_move(&self.state);
        match self.mode {
            SlotMode::SelfPlay => 0,
            SlotMode::VsOpponent {
                learner_seat,
                opp_id,
            } => {
                if actor == learner_seat {
                    0
                } else {
                    opp_id
                }
            }
        }
    }

    fn push_audit(&mut self, truncated: bool, data: &GameData) {
        let scores = self.state.scores.unwrap_or_else(|| {
            [
                self.state.players[0].victory_points(),
                self.state.players[1].victory_points(),
            ]
        });
        let winners = if truncated || !self.state.over {
            Vec::new()
        } else {
            engine::winners(&self.state).to_vec()
        };
        let (is_selfplay, learner_seat, opp_id) = match self.mode {
            SlotMode::SelfPlay => (true, 0, 0),
            SlotMode::VsOpponent {
                learner_seat,
                opp_id,
            } => (false, learner_seat, opp_id),
        };
        if self.audits.len() >= MAX_AUDITS_PER_SLOT {
            self.audits.remove(0);
        }
        let opp_seat = 1 - learner_seat;
        self.audits.push(PpoAuditGame {
            seed: self.game_seed,
            map_id: self.state.map_id_for(learner_seat),
            opp_map_id: self.state.map_id_for(opp_seat),
            episode_id: self.episode_id,
            is_selfplay,
            learner_seat,
            opp_id,
            scores,
            winners,
            decisions: self.game_decisions,
            truncated,
            seats: [
                collect_audit_seat(&self.state, 0, data),
                collect_audit_seat(&self.state, 1, data),
            ],
        });
    }

    fn reset_game(&mut self, cfg: &PpoEnvConfig, data: &GameData) {
        self.game_seq += 1;
        self.episode_id = self.episode_id.wrapping_add(self.n_envs as u64);
        if let Some(nm) = self.next_mode.take() {
            self.mode = nm;
        } else if let SlotMode::VsOpponent {
            learner_seat,
            opp_id,
        } = self.mode
        {
            // Alternate seats 50/50 on every reset for exact first/second-player symmetry!
            self.mode = SlotMode::VsOpponent {
                learner_seat: 1 - learner_seat,
                opp_id,
            };
        }
        self.game_seed = Self::derive_seed(cfg.base_seed, self.slot_id, self.game_seq);
        let seat_maps = Self::pick_seat_maps(self.slot_id, self.game_seq, self.mode, cfg);
        let mut state = engine::new_game_with_seat_maps(self.game_seed, seat_maps, data, cfg.use_py_rng);
        let actor0 = engine::to_move(&state);
        let tr = advance_forced_tracked(&mut state, actor0, data);
        self.state = state;
        self.options = tr.options;
        self.game_decisions = 0;
        self.has_open_learner_step = false;
        self.crossed_opp_since_learner = false;
        self.pre_break_money = None;
    }

    fn step_one(
        &mut self,
        action_idx: usize,
        cfg: &PpoEnvConfig,
        data: &GameData,
    ) -> SlotStepOutcome {
        let max_decisions = cfg.max_decisions;
        let was_policy = self.active_policy();
        let actor = engine::to_move(&self.state);
        let ep_id = self.episode_id;
        let cur_stats = if cfg.collect_inc_aux {
            cur_stats_i16(&self.state)
        } else {
            [0i16; 6]
        };

        let chosen = self.options[action_idx].clone();
        let (tr, break_occ, break_inc) = if cfg.collect_inc_aux {
            let (tr, evs) = public_events::capture_public_events_ret(|| {
                engine::step_trusted(&mut self.state, &chosen, data);
                advance_forced_tracked(&mut self.state, actor, data)
            });
            let mut occ = 0u8;
            let mut inc = [0.0f32; 2];
            for ev in &evs {
                match *ev {
                    PublicEvent::BreakIncomeBegin { money, .. } => {
                        self.pre_break_money = Some(money);
                    }
                    PublicEvent::BreakIncomeEnd { money, .. } => {
                        if let Some(pre) = self.pre_break_money.take() {
                            occ = occ.saturating_add(1);
                            inc[0] += (money[0] - pre[0]) as f32;
                            inc[1] += (money[1] - pre[1]) as f32;
                        }
                    }
                    _ => {}
                }
            }
            (tr, occ, inc)
        } else {
            engine::step_trusted(&mut self.state, &chosen, data);
            (
                advance_forced_tracked(&mut self.state, actor, data),
                0u8,
                [0.0f32; 2],
            )
        };
        self.game_decisions += 1;
        self.total_decisions += 1;
        if was_policy == 0 {
            self.total_learner_decisions += 1;
            self.has_open_learner_step = true;
        } else {
            self.total_opp_decisions += 1;
            self.crossed_opp_since_learner = true;
        }
        let is_over = self.state.over;
        let is_trunc = !is_over && (tr.options.is_empty() || self.game_decisions >= max_decisions);

        if was_policy == 0 {
            if is_over {
                let wins = engine::winners(&self.state);
                let scores = self.state.scores.unwrap_or_else(|| {
                    [
                        self.state.players[0].victory_points(),
                        self.state.players[1].victory_points(),
                    ]
                });
                let outcome = outcome_for_seat(&wins, actor);
                let margin = (scores[actor as usize] - scores[1 - (actor as usize)]) as f32;
                let faux = extract_final_aux(&self.state);
                self.total_games += 1;
                self.push_audit(false, data);
                self.reset_game(cfg, data);
                SlotStepOutcome::Learner(LearnerStepOut {
                    slot_id: self.slot_id as i32,
                    actor,
                    episode_id: ep_id,
                    done: 1,
                    truncated: 0,
                    outcome_actor: outcome,
                    vp_margin_actor: margin,
                    final_aux: Some(faux),
                    break_occ,
                    break_inc,
                    cur_stats,
                })
            } else if is_trunc {
                self.total_games += 1;
                self.truncated_games += 1;
                self.push_audit(true, data);
                self.reset_game(cfg, data);
                SlotStepOutcome::Learner(LearnerStepOut {
                    slot_id: self.slot_id as i32,
                    actor,
                    episode_id: ep_id,
                    done: 0,
                    truncated: 1,
                    outcome_actor: 0.0,
                    vp_margin_actor: 0.0,
                    final_aux: None,
                    break_occ,
                    break_inc,
                    cur_stats,
                })
            } else {
                self.options = tr.options;
                // Record whether an opponent forced frame was crossed right after this learner move
                self.crossed_opp_since_learner = tr.crossed_opp_turn;
                SlotStepOutcome::Learner(LearnerStepOut {
                    slot_id: self.slot_id as i32,
                    actor,
                    episode_id: ep_id,
                    done: 0,
                    truncated: 0,
                    outcome_actor: 0.0,
                    vp_margin_actor: 0.0,
                    final_aux: None,
                    break_occ,
                    break_inc,
                    cur_stats,
                })
            }
        } else {
            // Opponent acted in a VsOpponent slot
            let learner_seat = match self.mode {
                SlotMode::VsOpponent { learner_seat, .. } => learner_seat,
                SlotMode::SelfPlay => unreachable!("opp step on SelfPlay slot"),
            };
            let opp_break = if cfg.collect_inc_aux && break_occ > 0 && self.has_open_learner_step {
                Some(OppBreakEvent {
                    slot_id: self.slot_id as i32,
                    episode_id: ep_id,
                    break_occ,
                    break_inc,
                })
            } else {
                None
            };
            if is_over {
                let dt = if self.has_open_learner_step {
                    let wins = engine::winners(&self.state);
                    let scores = self.state.scores.unwrap_or_else(|| {
                        [
                            self.state.players[0].victory_points(),
                            self.state.players[1].victory_points(),
                        ]
                    });
                    Some(DelayedTerminal {
                        slot_id: self.slot_id as i32,
                        episode_id: ep_id,
                        learner_seat,
                        outcome_learner: outcome_for_seat(&wins, learner_seat),
                        vp_margin_learner: (scores[learner_seat as usize]
                            - scores[1 - (learner_seat as usize)])
                            as f32,
                        truncated: 0,
                        final_aux: Some(extract_final_aux(&self.state)),
                    })
                } else {
                    None
                };
                self.total_games += 1;
                self.push_audit(false, data);
                self.reset_game(cfg, data);
                SlotStepOutcome::Opp { delayed: dt, opp_break }
            } else if is_trunc {
                let dt = if self.has_open_learner_step {
                    Some(DelayedTerminal {
                        slot_id: self.slot_id as i32,
                        episode_id: ep_id,
                        learner_seat,
                        outcome_learner: 0.0,
                        vp_margin_learner: 0.0,
                        truncated: 1,
                        final_aux: None,
                    })
                } else {
                    None
                };
                self.total_games += 1;
                self.truncated_games += 1;
                self.push_audit(true, data);
                self.reset_game(cfg, data);
                SlotStepOutcome::Opp { delayed: dt, opp_break }
            } else {
                self.options = tr.options;
                // `crossed_opp_since_learner` stays true until learner acts next!
                SlotStepOutcome::Opp { delayed: None, opp_break }
            }
        }
    }
}

fn compute_pool_modes(n_envs: usize, pool_fraction: f32) -> Vec<SlotMode> {
    let frac = pool_fraction.clamp(0.0, 1.0);
    let n_opp = ((n_envs as f32) * frac).round() as usize;
    let n_sp = n_envs.saturating_sub(n_opp);
    let mut modes = Vec::with_capacity(n_envs);
    for i in 0..n_envs {
        if i < n_sp {
            modes.push(SlotMode::SelfPlay);
        } else {
            modes.push(SlotMode::VsOpponent {
                learner_seat: ((i - n_sp) % 2) as u8,
                opp_id: 1,
            });
        }
    }
    modes
}

/// Multi-core zero-copy vectorized PPO environment with fused single-barrier `step + encode`.
pub struct PpoVecEnv {
    cfg: PpoEnvConfig,
    pool: rayon::ThreadPool,
    slots: Vec<PpoSlot>,
    cur_learner_slots: Vec<usize>,
    cur_opp_slots: Vec<usize>,
    /// Saved `StepMeta` if `step_and_encode_*` stepped envs then hit `BufferTooSmall`; retrying
    /// `step_and_encode_*` with a resized buffer re-encodes WITHOUT double-stepping!
    pending_overflow_meta: Option<StepMeta>,
}

impl PpoVecEnv {
    pub fn new(cfg: PpoEnvConfig, data: &GameData) -> Self {
        assert!(cfg.n_envs > 0, "n_envs must be > 0");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.num_threads.max(1))
            .build()
            .expect("failed to build PpoVecEnv rayon threadpool");
        let modes = compute_pool_modes(cfg.n_envs, cfg.pool_fraction);
        let slots: Vec<PpoSlot> = pool.install(|| {
            (0..cfg.n_envs)
                .into_par_iter()
                .map(|sid| PpoSlot::new(sid, cfg.n_envs, modes[sid], &cfg, data))
                .collect()
        });
        let n_envs = cfg.n_envs;
        let mut env = Self {
            cfg,
            pool,
            slots,
            cur_learner_slots: Vec::with_capacity(n_envs),
            cur_opp_slots: Vec::with_capacity(n_envs),
            pending_overflow_meta: None,
        };
        env.refresh_partitions();
        env
    }

    pub fn n_envs(&self) -> usize {
        self.cfg.n_envs
    }

    pub fn config(&self) -> PpoEnvConfig {
        self.cfg.clone()
    }

    pub fn set_map_weights(&mut self, weights: Vec<f32>) {
        self.cfg.map_weights = weights;
    }

    pub fn set_opp_map_weights(&mut self, weights: Vec<f32>) {
        self.cfg.opp_map_weights = weights;
    }

    pub fn num_learner_slots(&self) -> usize {
        self.cur_learner_slots.len()
    }

    pub fn num_opp_slots(&self) -> usize {
        self.cur_opp_slots.len()
    }

    fn refresh_partitions(&mut self) {
        self.cur_learner_slots.clear();
        self.cur_opp_slots.clear();
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.active_policy() == 0 {
                self.cur_learner_slots.push(i);
            } else {
                self.cur_opp_slots.push(i);
            }
        }
    }

    /// Update the fraction of `VsOpponent` slots (`immediate=false` applies cleanly on next reset;
    /// `immediate=true` updates active modes right away — call `encode_initial_into` afterward).
    pub fn set_pool_fraction(&mut self, pool_fraction: f32, immediate: bool) {
        self.cfg.pool_fraction = pool_fraction.clamp(0.0, 1.0);
        let modes = compute_pool_modes(self.cfg.n_envs, self.cfg.pool_fraction);
        self.set_slot_modes(&modes, immediate)
            .expect("internal modes len mismatch");
    }

    /// Explicit per-slot mode configuration.
    pub fn set_slot_modes(&mut self, modes: &[SlotMode], immediate: bool) -> Result<(), PpoError> {
        if modes.len() != self.slots.len() {
            return Err(PpoError::InvalidState(format!(
                "modes len {} != n_envs {}",
                modes.len(),
                self.slots.len()
            )));
        }
        for (slot, &m) in self.slots.iter_mut().zip(modes.iter()) {
            if immediate {
                slot.mode = m;
                slot.next_mode = None;
            } else {
                slot.next_mode = Some(m);
            }
        }
        if immediate {
            self.refresh_partitions();
        }
        Ok(())
    }

    pub fn take_pending_step_meta(&mut self) -> Option<StepMeta> {
        self.pending_overflow_meta.take()
    }

    #[inline]
    fn learner_enc_cfg(&self) -> EncodeConfig {
        EncodeConfig {
            max_seats: 2,
            privileged: self.cfg.privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
        }
    }

    #[inline]
    fn opp_enc_cfg(&self) -> EncodeConfig {
        EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
        }
    }

    /// Encode current states of all active learner (and optional opponent) slots without stepping.
    pub fn encode_initial_into(
        &self,
        learner_state_buf: &mut PackedStateBuffers<'_>,
        learner_opt_buf: &mut PackedOptionBuffers<'_>,
        opp_bufs: Option<(&mut PackedStateBuffers<'_>, &mut PackedOptionBuffers<'_>)>,
        data: &GameData,
    ) -> Result<InitialEncodeMeta, PpoError> {
        let l_cfg = self.learner_enc_cfg();
        let o_cfg = self.opp_enc_cfg();

        if !self.cur_opp_slots.is_empty() && opp_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "opponent slots active; opp_buf must be provided".to_string(),
            ));
        }

        let (l_res, o_res) = self.pool.install(|| -> Result<_, PpoError> {
            let l_items: Vec<(&GameState, &[ActionKey])> = self
                .cur_learner_slots
                .iter()
                .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                .collect();
            let lr = encode_batch_packed_into(
                &l_items,
                l_cfg,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
            )
            .map_err(PpoError::BufferTooSmall)?;

            let or = if let Some((osb, oob)) = opp_bufs {
                let o_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_opp_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                encode_batch_packed_into(&o_items, o_cfg, data, osb, Some(oob))
                    .map_err(PpoError::BufferTooSmall)?
            } else {
                arknova_encode::PackedEncodeResult {
                    batch_size: 0,
                    total_options: 0,
                    pack_len: 1,
                }
            };
            Ok((lr, or))
        })?;

        let n_l = self.cur_learner_slots.len();
        let mut learner_slots = Vec::with_capacity(n_l);
        let mut actor = Vec::with_capacity(n_l);
        let mut is_turn = Vec::with_capacity(n_l);
        let mut crossed_opp_turn = Vec::with_capacity(n_l);
        let mut episode_id = Vec::with_capacity(n_l);
        let mut turn_number = Vec::with_capacity(n_l);
        let mut boot_cur_stats = if self.cfg.collect_inc_aux {
            Some(Vec::with_capacity(n_l * 6))
        } else {
            None
        };
        let mut boot_in_break_phase2 = if self.cfg.collect_inc_aux {
            Some(Vec::with_capacity(n_l))
        } else {
            None
        };
        for &si in &self.cur_learner_slots {
            let s = &self.slots[si];
            learner_slots.push(si as i32);
            actor.push(engine::to_move(&s.state));
            is_turn.push(is_turn_frame(&s.state));
            crossed_opp_turn.push(u8::from(s.crossed_opp_since_learner));
            episode_id.push(s.episode_id);
            turn_number.push(total_turn_number(&s.state));
            if let Some(ref mut bcs) = boot_cur_stats {
                bcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut bip) = boot_in_break_phase2 {
                bip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let opp_slots: Vec<i32> = self.cur_opp_slots.iter().map(|&si| si as i32).collect();

        Ok(InitialEncodeMeta {
            n_l: l_res.batch_size,
            m_l: l_res.total_options,
            pack_l: l_res.pack_len,
            n_o: o_res.batch_size,
            m_o: o_res.total_options,
            pack_o: o_res.pack_len,
            learner_slots,
            opp_slots,
            actor,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            boot_cur_stats,
            boot_in_break_phase2,
        })
    }

    /// Encode ALL `n_envs` slots (state-only, skipping options completely!) for exact end-of-rollout
    /// `V_world` bootstrap across both `SelfPlay` and `VsOpponent` slots.
    pub fn encode_all_for_bootstrap_into(
        &self,
        state_buf: &mut PackedStateBuffers<'_>,
        data: &GameData,
    ) -> Result<BootstrapMeta, PpoError> {
        let cfg = self.learner_enc_cfg();
        let empty_opts: &[ActionKey] = &[];
        let res = self.pool.install(|| {
            let items: Vec<(&GameState, &[ActionKey])> =
                self.slots.iter().map(|s| (&s.state, empty_opts)).collect();
            encode_batch_packed_into(&items, cfg, data, state_buf, None)
                .map_err(PpoError::BufferTooSmall)
        })?;

        let n = self.slots.len();
        let mut actor = Vec::with_capacity(n);
        let mut is_turn = Vec::with_capacity(n);
        let mut crossed_opp_turn = Vec::with_capacity(n);
        let mut episode_id = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);
        let mut boot_cur_stats = if self.cfg.collect_inc_aux {
            Some(Vec::with_capacity(n * 6))
        } else {
            None
        };
        let mut boot_in_break_phase2 = if self.cfg.collect_inc_aux {
            Some(Vec::with_capacity(n))
        } else {
            None
        };
        for s in &self.slots {
            actor.push(engine::to_move(&s.state));
            is_turn.push(is_turn_frame(&s.state));
            crossed_opp_turn.push(u8::from(s.crossed_opp_since_learner));
            episode_id.push(s.episode_id);
            turn_number.push(total_turn_number(&s.state));
            if let Some(ref mut bcs) = boot_cur_stats {
                bcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut bip) = boot_in_break_phase2 {
                bip.push(u8::from(s.pre_break_money.is_some()));
            }
        }

        Ok(BootstrapMeta {
            n_envs: res.batch_size,
            pack_len: res.pack_len,
            actor,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            boot_cur_stats,
            boot_in_break_phase2,
        })
    }

    /// Pure self-play single-call fused `step + advance_forced + reset + encode` inside ONE Rayon
    /// `pool.install`. Idempotent on `BufferTooSmall` retry (re-encodes without double-stepping!).
    pub fn step_and_encode_into(
        &mut self,
        actions: &[i32],
        learner_state_buf: &mut PackedStateBuffers<'_>,
        learner_opt_buf: &mut PackedOptionBuffers<'_>,
        data: &GameData,
    ) -> Result<StepMeta, PpoError> {
        if !self.cur_opp_slots.is_empty() {
            return Err(PpoError::InvalidState(
                "opponent slots active; use step_and_encode_dual_into".to_string(),
            ));
        }

        // Idempotent retry path after a previous `BufferTooSmall`: re-encode WITHOUT double-stepping!
        if self.pending_overflow_meta.is_some() {
            let l_cfg = self.learner_enc_cfg();
            let er = self.pool.install(|| {
                let items: Vec<(&GameState, &[ActionKey])> = self
                    .slots
                    .iter()
                    .map(|s| (&s.state, s.options.as_slice()))
                    .collect();
                encode_batch_packed_into(
                    &items,
                    l_cfg,
                    data,
                    learner_state_buf,
                    Some(learner_opt_buf),
                )
            });
            return match er {
                Ok(lr) => {
                    let mut meta = self.pending_overflow_meta.take().unwrap();
                    meta.n_l = lr.batch_size;
                    meta.m_l = lr.total_options;
                    meta.pack_l = lr.pack_len;
                    Ok(meta)
                }
                Err(msg) => Err(PpoError::BufferTooSmall(msg)),
            };
        }

        if actions.len() != self.slots.len() {
            return Err(PpoError::InvalidAction(format!(
                "actions len {} != n_envs {}",
                actions.len(),
                self.slots.len()
            )));
        }
        // Validate every action BEFORE mutating any slot!
        for (i, &a) in actions.iter().enumerate() {
            let n_opts = self.slots[i].options.len();
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "slot {i}: action_idx {a} out of range [0, {n_opts})"
                )));
            }
        }

        let cfg = &self.cfg;
        let l_cfg = self.learner_enc_cfg();

        let (outcomes, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = self
                .slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(actions[i] as usize, cfg, data))
                .collect();

            let any_opp = self.slots.iter().any(|s| s.active_policy() != 0);
            if any_opp {
                return (outcomes, None);
            }

            let items: Vec<(&GameState, &[ActionKey])> = self
                .slots
                .iter()
                .map(|s| (&s.state, s.options.as_slice()))
                .collect();
            let er = encode_batch_packed_into(
                &items,
                l_cfg,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
            );
            (outcomes, Some(er))
        });

        self.refresh_partitions();
        let mut meta = self.assemble_step_meta(outcomes);

        match enc_res {
            Some(Ok(lr)) => {
                meta.n_l = lr.batch_size;
                meta.m_l = lr.total_options;
                meta.pack_l = lr.pack_len;
                Ok(meta)
            }
            Some(Err(msg)) => {
                self.pending_overflow_meta = Some(meta);
                Err(PpoError::BufferTooSmall(msg))
            }
            None => {
                self.pending_overflow_meta = Some(meta);
                Err(PpoError::InvalidState(
                    "deferred opponent mode activated on episode reset; call step_and_encode_dual_into".to_string(),
                ))
            }
        }
    }

    /// Mixed Self-Play + `K=1` PFSP/EMA Opponent single-call fused `step + dual encode` inside ONE
    /// Rayon `pool.install`! Opponent buffer uses `privileged = false` (policy-only).
    /// Idempotent on `BufferTooSmall` retry (re-encodes without double-stepping!).
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_encode_dual_into(
        &mut self,
        learner_actions: &[i32],
        opp_actions: &[i32],
        learner_state_buf: &mut PackedStateBuffers<'_>,
        learner_opt_buf: &mut PackedOptionBuffers<'_>,
        opp_state_buf: &mut PackedStateBuffers<'_>,
        opp_opt_buf: &mut PackedOptionBuffers<'_>,
        data: &GameData,
    ) -> Result<StepMeta, PpoError> {
        let l_cfg = self.learner_enc_cfg();
        let o_cfg = self.opp_enc_cfg();

        // Idempotent retry path after a previous `BufferTooSmall`: re-encode WITHOUT double-stepping!
        if self.pending_overflow_meta.is_some() {
            let dual_res = self.pool.install(|| {
                let l_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_learner_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let lr = encode_batch_packed_into(
                    &l_items,
                    l_cfg,
                    data,
                    learner_state_buf,
                    Some(learner_opt_buf),
                )?;
                let o_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_opp_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let or = encode_batch_packed_into(
                    &o_items,
                    o_cfg,
                    data,
                    opp_state_buf,
                    Some(opp_opt_buf),
                )?;
                Ok::<_, String>((lr, or))
            });
            return match dual_res {
                Ok((lr, or)) => {
                    let mut meta = self.pending_overflow_meta.take().unwrap();
                    meta.n_l = lr.batch_size;
                    meta.m_l = lr.total_options;
                    meta.pack_l = lr.pack_len;
                    meta.n_o = or.batch_size;
                    meta.m_o = or.total_options;
                    meta.pack_o = or.pack_len;
                    Ok(meta)
                }
                Err(msg) => Err(PpoError::BufferTooSmall(msg)),
            };
        }

        if learner_actions.len() != self.cur_learner_slots.len() {
            return Err(PpoError::InvalidAction(format!(
                "learner_actions len {} != cur_learner_slots {}",
                learner_actions.len(),
                self.cur_learner_slots.len()
            )));
        }
        if opp_actions.len() != self.cur_opp_slots.len() {
            return Err(PpoError::InvalidAction(format!(
                "opp_actions len {} != cur_opp_slots {}",
                opp_actions.len(),
                self.cur_opp_slots.len()
            )));
        }

        let mut slot_actions = vec![0usize; self.slots.len()];
        for (&si, &a) in self.cur_learner_slots.iter().zip(learner_actions.iter()) {
            let n_opts = self.slots[si].options.len();
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "learner slot {si}: action_idx {a} out of range [0, {n_opts})"
                )));
            }
            slot_actions[si] = a as usize;
        }
        for (&si, &a) in self.cur_opp_slots.iter().zip(opp_actions.iter()) {
            let n_opts = self.slots[si].options.len();
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "opp slot {si}: action_idx {a} out of range [0, {n_opts})"
                )));
            }
            slot_actions[si] = a as usize;
        }

        let cfg = &self.cfg;

        let (outcomes, new_l_slots, new_o_slots, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = self
                .slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(slot_actions[i], cfg, data))
                .collect();

            let mut new_l = Vec::with_capacity(self.slots.len());
            let mut new_o = Vec::with_capacity(self.slots.len());
            for (i, slot) in self.slots.iter().enumerate() {
                if slot.active_policy() == 0 {
                    new_l.push(i);
                } else {
                    new_o.push(i);
                }
            }

            let l_items: Vec<(&GameState, &[ActionKey])> = new_l
                .iter()
                .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                .collect();
            let l_res = encode_batch_packed_into(
                &l_items,
                l_cfg,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
            );

            let dual_res = match l_res {
                Ok(lr) => {
                    let o_items: Vec<(&GameState, &[ActionKey])> = new_o
                        .iter()
                        .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                        .collect();
                    encode_batch_packed_into(
                        &o_items,
                        o_cfg,
                        data,
                        opp_state_buf,
                        Some(opp_opt_buf),
                    )
                    .map(|or| (lr, or))
                }
                Err(e) => Err(e),
            };
            (outcomes, new_l, new_o, dual_res)
        });

        self.cur_learner_slots = new_l_slots;
        self.cur_opp_slots = new_o_slots;
        let mut meta = self.assemble_step_meta(outcomes);

        match enc_res {
            Ok((lr, or)) => {
                meta.n_l = lr.batch_size;
                meta.m_l = lr.total_options;
                meta.pack_l = lr.pack_len;
                meta.n_o = or.batch_size;
                meta.m_o = or.total_options;
                meta.pack_o = or.pack_len;
                Ok(meta)
            }
            Err(msg) => {
                self.pending_overflow_meta = Some(meta);
                Err(PpoError::BufferTooSmall(msg))
            }
        }
    }

    fn assemble_step_meta(&self, outcomes: Vec<SlotStepOutcome>) -> StepMeta {
        let collect_inc = self.cfg.collect_inc_aux;
        let cap_l = outcomes.len();
        let mut prev_slots = Vec::with_capacity(cap_l);
        let mut prev_actor = Vec::with_capacity(cap_l);
        let mut prev_episode_id = Vec::with_capacity(cap_l);
        let mut done = Vec::with_capacity(cap_l);
        let mut truncated = Vec::with_capacity(cap_l);
        let mut outcome_actor = Vec::with_capacity(cap_l);
        let mut vp_margin_actor = Vec::with_capacity(cap_l);
        let mut final_aux = Vec::new();
        let mut delayed_terminals = Vec::new();
        let mut step_break_occ = if collect_inc {
            Some(Vec::with_capacity(cap_l))
        } else {
            None
        };
        let mut step_break_inc = if collect_inc {
            Some(Vec::with_capacity(cap_l * 2))
        } else {
            None
        };
        let mut step_cur_stats = if collect_inc {
            Some(Vec::with_capacity(cap_l * 6))
        } else {
            None
        };
        let mut opp_break_events = Vec::new();

        for o in outcomes {
            match o {
                SlotStepOutcome::Learner(ls) => {
                    let local_i = prev_slots.len();
                    prev_slots.push(ls.slot_id);
                    prev_actor.push(ls.actor);
                    prev_episode_id.push(ls.episode_id);
                    done.push(ls.done);
                    truncated.push(ls.truncated);
                    outcome_actor.push(ls.outcome_actor);
                    vp_margin_actor.push(ls.vp_margin_actor);
                    if let Some(fa) = ls.final_aux {
                        final_aux.push((local_i, fa));
                    }
                    if let Some(ref mut sbo) = step_break_occ {
                        sbo.push(ls.break_occ);
                    }
                    if let Some(ref mut sbi) = step_break_inc {
                        sbi.extend_from_slice(&ls.break_inc);
                    }
                    if let Some(ref mut scs) = step_cur_stats {
                        scs.extend_from_slice(&ls.cur_stats);
                    }
                }
                SlotStepOutcome::Opp { delayed, opp_break } => {
                    if let Some(dt) = delayed {
                        delayed_terminals.push(dt);
                    }
                    if let Some(ob) = opp_break {
                        opp_break_events.push(ob);
                    }
                }
            }
        }

        let n_l = self.cur_learner_slots.len();
        let mut learner_slots = Vec::with_capacity(n_l);
        let mut next_actor = Vec::with_capacity(n_l);
        let mut next_is_turn = Vec::with_capacity(n_l);
        let mut next_crossed_opp_turn = Vec::with_capacity(n_l);
        let mut next_episode_id = Vec::with_capacity(n_l);
        let mut next_turn_number = Vec::with_capacity(n_l);
        let mut next_boot_cur_stats = if collect_inc {
            Some(Vec::with_capacity(n_l * 6))
        } else {
            None
        };
        let mut next_boot_in_break_phase2 = if collect_inc {
            Some(Vec::with_capacity(n_l))
        } else {
            None
        };
        for &si in &self.cur_learner_slots {
            let s = &self.slots[si];
            learner_slots.push(si as i32);
            next_actor.push(engine::to_move(&s.state));
            next_is_turn.push(is_turn_frame(&s.state));
            next_crossed_opp_turn.push(u8::from(s.crossed_opp_since_learner));
            next_episode_id.push(s.episode_id);
            next_turn_number.push(total_turn_number(&s.state));
            if let Some(ref mut nbcs) = next_boot_cur_stats {
                nbcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut nbip) = next_boot_in_break_phase2 {
                nbip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let opp_slots: Vec<i32> = self.cur_opp_slots.iter().map(|&si| si as i32).collect();

        StepMeta {
            prev_slots,
            prev_actor,
            prev_episode_id,
            done,
            truncated,
            outcome_actor,
            vp_margin_actor,
            final_aux,
            delayed_terminals,
            step_break_occ,
            step_break_inc,
            step_cur_stats,
            opp_break_events,
            n_l,
            m_l: 0,
            pack_l: 1,
            n_o: opp_slots.len(),
            m_o: 0,
            pack_o: 1,
            learner_slots,
            opp_slots,
            next_actor,
            next_is_turn,
            next_crossed_opp_turn,
            next_episode_id,
            next_turn_number,
            next_boot_cur_stats,
            next_boot_in_break_phase2,
        }
    }

    pub fn drain_completed_audits(&mut self) -> Vec<PpoAuditGame> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            if !s.audits.is_empty() {
                out.append(&mut s.audits);
            }
        }
        out
    }

    pub fn stats(&self) -> PpoStats {
        let mut st = PpoStats::default();
        for s in &self.slots {
            st.total_decisions += s.total_decisions;
            st.total_learner_decisions += s.total_learner_decisions;
            st.total_opp_decisions += s.total_opp_decisions;
            st.total_games += s.total_games;
            st.truncated_games += s.truncated_games;
            st.pending_audits += s.audits.len();
        }
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_encode::vocab as V;

    struct OwnedBufs {
        scalars: Vec<f32>,
        context: Vec<i16>,
        packed_card_ids: Vec<i16>,
        packed_set_extras: Vec<f32>,
        packed_slot_kind: Vec<u8>,
        maps_dyn: Vec<u8>,
        maps_bid: Vec<i16>,
        priv_sets: Vec<i16>,
        priv_positions: Vec<f32>,
        priv_scalars: Vec<f32>,
        option_words: Vec<i16>,
        option_cards: Vec<i16>,
        option_numbers: Vec<f32>,
        option_cell_ids: Vec<u8>,
        option_packed_slots: Vec<i16>,
        option_build_cat: Vec<u8>,
        counts: Vec<i32>,
        owner: Vec<i32>,
        privileged: bool,
    }

    impl OwnedBufs {
        fn new(n_envs: usize, max_opts: usize, v18: bool, privileged: bool) -> Self {
            let se = if v18 { V::SET_EXTRA + 5 } else { V::SET_EXTRA };
            let cf = if v18 {
                V::CELL_FEATURES + 2
            } else {
                V::CELL_FEATURES
            };
            Self {
                scalars: vec![0.0; n_envs * V::TOTAL_SCALARS_2P],
                context: vec![0; n_envs * 2],
                packed_card_ids: vec![0; n_envs * V::N_SET_SLOTS_2P],
                packed_set_extras: vec![0.0; n_envs * V::N_SET_SLOTS_2P * se],
                packed_slot_kind: vec![0; n_envs * V::N_SET_SLOTS_2P],
                maps_dyn: vec![0; n_envs * 2 * V::N_CELLS * cf],
                maps_bid: vec![0; n_envs * 2],
                priv_sets: vec![0; n_envs * V::PRIV_SLOTS],
                priv_positions: vec![0.0; n_envs * V::PRIV_SLOTS],
                priv_scalars: vec![0.0; n_envs * V::PRIV_SCALARS],
                option_words: vec![0; max_opts * 3],
                option_cards: vec![0; max_opts * 5],
                option_numbers: vec![0.0; max_opts * 15],
                option_cell_ids: vec![0; max_opts * V::MAX_OPTION_CELLS],
                option_packed_slots: vec![0; max_opts * 5],
                option_build_cat: vec![0; max_opts],
                counts: vec![0; n_envs],
                owner: vec![0; max_opts],
                privileged,
            }
        }

        fn as_parts(&mut self) -> (PackedStateBuffers<'_>, PackedOptionBuffers<'_>) {
            let sb = PackedStateBuffers {
                scalars: &mut self.scalars,
                context: &mut self.context,
                packed_card_ids: &mut self.packed_card_ids,
                packed_set_extras: &mut self.packed_set_extras,
                packed_slot_kind: &mut self.packed_slot_kind,
                maps_dyn: &mut self.maps_dyn,
                maps_bid: &mut self.maps_bid,
                priv_sets: if self.privileged {
                    Some(&mut self.priv_sets)
                } else {
                    None
                },
                priv_positions: if self.privileged {
                    Some(&mut self.priv_positions)
                } else {
                    None
                },
                priv_scalars: if self.privileged {
                    Some(&mut self.priv_scalars)
                } else {
                    None
                },
            };
            let ob = PackedOptionBuffers {
                option_words: &mut self.option_words,
                option_cards: &mut self.option_cards,
                option_numbers: &mut self.option_numbers,
                option_cell_ids: &mut self.option_cell_ids,
                option_packed_slots: &mut self.option_packed_slots,
                option_build_cat: &mut self.option_build_cat,
                counts: &mut self.counts,
                owner: &mut self.owner,
            };
            (sb, ob)
        }
    }

    #[test]
    fn ppo_selfplay_full_episodes_and_audits() {
        let gd = game_data();
        let n = 32;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 12345,
            num_threads: 4,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: MapId::ALL_10.to_vec(),
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, n * 96, true, true);
        let init = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap()
        };
        assert_eq!(init.n_l, n);
        assert_eq!(init.n_o, 0);

        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut done_cnt = 0usize;
        let mut saw_same_actor_chain = false;
        let mut saw_actor_flip = false;
        let mut cur_actor = init.actor.clone();
        let mut cur_ep = init.episode_id.clone();

        for _ in 0..900 {
            let mut acts = Vec::with_capacity(n);
            for &cnt in bufs.counts.iter().take(n) {
                let c = cnt as usize;
                assert!(c >= 2, "advance_forced must leave >= 2 legal options");
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                acts.push((rng as usize % c) as i32);
            }
            let meta = {
                let (mut sb, mut ob) = bufs.as_parts();
                env.step_and_encode_into(&acts, &mut sb, &mut ob, gd)
                    .unwrap()
            };
            assert_eq!(meta.prev_actor, cur_actor);
            assert_eq!(meta.prev_episode_id, cur_ep);
            assert_eq!(meta.delayed_terminals.len(), 0);
            let mut fa_map = std::collections::HashMap::new();
            for &(li, fa) in &meta.final_aux {
                fa_map.insert(li, fa);
            }
            for i in 0..n {
                if meta.done[i] == 1 {
                    done_cnt += 1;
                    assert_eq!(meta.truncated[i], 0);
                    let fa = fa_map.get(&i).expect("done entry must have final_aux");
                    let a = meta.prev_actor[i] as usize;
                    let exp_mgn = (fa.final_vp[a] - fa.final_vp[1 - a]) as f32;
                    assert_eq!(meta.vp_margin_actor[i], exp_mgn);
                    assert!(fa.total_turns > 0);
                    assert_eq!(meta.next_episode_id[i], cur_ep[i] + (n as u64));
                    assert_eq!(meta.next_crossed_opp_turn[i], 0);
                } else if meta.truncated[i] == 1 {
                    assert_eq!(meta.outcome_actor[i], 0.0);
                    assert_eq!(meta.next_episode_id[i], cur_ep[i] + (n as u64));
                } else {
                    assert_eq!(meta.next_episode_id[i], cur_ep[i]);
                    if meta.next_actor[i] == cur_actor[i] {
                        saw_same_actor_chain = true;
                    } else {
                        saw_actor_flip = true;
                    }
                }
            }
            cur_actor = meta.next_actor;
            cur_ep = meta.next_episode_id;
            if done_cnt >= 20 {
                break;
            }
        }
        assert!(done_cnt >= 20);
        assert!(saw_same_actor_chain);
        assert!(saw_actor_flip);
        assert_eq!(
            env.drain_completed_audits().len(),
            env.stats().total_games as usize
        );
    }

    #[test]
    fn ppo_truncation_cap_resets_without_fake_done() {
        let gd = game_data();
        let n = 16;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 5555,
            num_threads: 2,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 12,
            use_py_rng: false,
            map_pool: vec![MapId::Map0],
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, n * 96, true, true);
        let init = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap()
        };
        let mut prev_eps = init.episode_id;
        let mut trunc_seen = 0usize;
        for _ in 0..25 {
            let acts = vec![0i32; n];
            let meta = {
                let (mut sb, mut ob) = bufs.as_parts();
                env.step_and_encode_into(&acts, &mut sb, &mut ob, gd)
                    .unwrap()
            };
            for i in 0..n {
                if meta.truncated[i] == 1 {
                    trunc_seen += 1;
                    assert_eq!(meta.done[i], 0);
                    assert_eq!(meta.outcome_actor[i], 0.0);
                    assert_eq!(meta.next_episode_id[i], prev_eps[i] + (n as u64));
                }
            }
            prev_eps = meta.next_episode_id;
        }
        assert!(trunc_seen >= n);
        assert_eq!(env.stats().truncated_games as usize, trunc_seen);
    }

    #[test]
    fn ppo_vs_opponent_dual_mode_and_delayed_terminals() {
        let gd = game_data();
        let n = 32;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 77777,
            num_threads: 4,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.5,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: MapId::ALL_10.to_vec(),
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut l_bufs = OwnedBufs::new(n, n * 96, true, true);
        let mut o_bufs = OwnedBufs::new(n, n * 96, true, false);
        o_bufs.priv_sets.fill(-77);

        let init = {
            let (mut lsb, mut lob) = l_bufs.as_parts();
            let (mut osb, mut oob) = o_bufs.as_parts();
            env.encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
                .unwrap()
        };
        assert_eq!(init.n_l + init.n_o, n);
        assert!(init.n_o > 0);

        let mut cur_n_l = init.n_l;
        let mut cur_n_o = init.n_o;
        let mut rng: u64 = 0xDEAD_BEEF_1337_4242;
        let mut delayed_cnt = 0usize;
        let mut crossed_opp_incoming = 0usize;

        for _ in 0..1200 {
            let mut l_acts = Vec::with_capacity(cur_n_l);
            for &cnt in l_bufs.counts.iter().take(cur_n_l) {
                let c = cnt as usize;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                l_acts.push((rng as usize % c) as i32);
            }
            let mut o_acts = Vec::with_capacity(cur_n_o);
            for &cnt in o_bufs.counts.iter().take(cur_n_o) {
                let c = cnt as usize;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                o_acts.push((rng as usize % c) as i32);
            }
            let meta = {
                let (mut lsb, mut lob) = l_bufs.as_parts();
                let (mut osb, mut oob) = o_bufs.as_parts();
                env.step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap()
            };
            assert_eq!(meta.n_l + meta.n_o, n);
            for &c in &meta.next_crossed_opp_turn {
                crossed_opp_incoming += c as usize;
            }
            for dt in &meta.delayed_terminals {
                delayed_cnt += 1;
                assert!(dt.slot_id >= 16 && (dt.slot_id as usize) < n);
                assert!(dt.episode_id > 0);
                if dt.truncated == 0 {
                    let fa = dt
                        .final_aux
                        .expect("non-truncated delayed terminal must have final_aux");
                    let ls = dt.learner_seat as usize;
                    assert_eq!(
                        dt.vp_margin_learner,
                        (fa.final_vp[ls] - fa.final_vp[1 - ls]) as f32
                    );
                }
            }
            cur_n_l = meta.n_l;
            cur_n_o = meta.n_o;
            if delayed_cnt >= 4 {
                break;
            }
        }
        assert!(delayed_cnt >= 4);
        assert!(crossed_opp_incoming > 100);
        assert!(o_bufs.priv_sets.iter().all(|&x| x == -77));

        let mut boot_bufs = OwnedBufs::new(n, 1, true, true);
        let bm = {
            let (mut bsb, _) = boot_bufs.as_parts();
            env.encode_all_for_bootstrap_into(&mut bsb, gd).unwrap()
        };
        assert_eq!(bm.n_envs, n);
        assert_eq!(bm.crossed_opp_turn.len(), n);
    }

    #[test]
    fn ppo_idempotent_buffer_overflow_retry_never_double_steps() {
        let gd = game_data();
        let n = 8;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 99,
            num_threads: 2,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, n * 96, true, true);
        {
            let (mut sb, mut ob) = bufs.as_parts();
            env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();
        }
        // Invalid action must fail BEFORE stepping
        let err = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&vec![99999i32; n], &mut sb, &mut ob, gd)
                .unwrap_err()
        };
        assert!(matches!(err, PpoError::InvalidAction(_)));
        assert_eq!(env.stats().total_decisions, 0);

        // Overflow during step_and_encode_into: retry with bigger buffer must NOT double-step!
        let mut tiny = OwnedBufs::new(n, 4, true, true);
        let ok_acts = vec![0i32; n];
        let err2 = {
            let (mut sb, mut ob) = tiny.as_parts();
            env.step_and_encode_into(&ok_acts, &mut sb, &mut ob, gd)
                .unwrap_err()
        };
        assert!(matches!(err2, PpoError::BufferTooSmall(_)));
        assert_eq!(env.stats().total_decisions, n as u64);

        // Retry with full-size buffer succeeds cleanly with exact step-1 count (no double-step!)
        let retry_meta = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&ok_acts, &mut sb, &mut ob, gd)
                .unwrap()
        };
        assert_eq!(retry_meta.n_l, n);
        assert!(retry_meta.m_l >= 2 * n);
        assert_eq!(
            env.stats().total_decisions,
            n as u64,
            "retry must NEVER double-step!"
        );
    }

    #[test]
    fn family_balanced_map_weights_25map_distribution() {
        let pool = MapId::ALL_25.to_vec();
        let weights = MapId::family_balanced_weights(&pool);
        assert_eq!(weights.len(), 25);
        let wsum: f32 = weights.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-5, "weights sum={wsum}");

        // Verify twin pairs have identical mechanic bits and family_id
        for &m in &pool {
            if !m.has_twin_side() {
                assert!(
                    (weights[pool.iter().position(|&x| x == m).unwrap()] - (1.0 / 17.0)).abs() < 1e-6
                );
            } else {
                assert!(
                    (weights[pool.iter().position(|&x| x == m).unwrap()] - (1.0 / 34.0)).abs() < 1e-6
                );
            }
        }
        assert_eq!(MapId::Plan1.family_id(), MapId::Plan1a.family_id());
        assert_eq!(MapId::Plan1.v19_mechanic_bits(), MapId::Plan1a.v19_mechanic_bits());
        assert!(!MapId::Plan1.is_alt_side() && MapId::Plan1a.is_alt_side());

        let cfg = PpoEnvConfig {
            base_seed: 20262500,
            map_pool: pool.clone(),
            map_weights: weights,
            ..Default::default()
        };
        let mut counts = [0usize; MapId::COUNT];
        let n_slots = 500usize;
        let n_seqs = 50u64;
        let total = (n_slots as u64 * n_seqs) as f64;
        for slot in 0..n_slots {
            for seq in 1..=n_seqs {
                let [m0, m1] = PpoSlot::pick_seat_maps(slot, seq, SlotMode::SelfPlay, &cfg);
                assert_eq!(m0, m1, "mirror selfplay must assign same map");
                counts[m0.idx()] += 1;
            }
        }
        let mut fam_counts = [0usize; MapId::FAMILY_COUNT];
        for &m in &pool {
            let p = counts[m.idx()] as f64 / total;
            fam_counts[m.family_id() as usize] += counts[m.idx()];
            if m.has_twin_side() {
                assert!(
                    (0.023..=0.036).contains(&p),
                    "twin map {:?} freq {p:.4} out of expected ~0.0294 range",
                    m
                );
            } else {
                assert!(
                    (0.051..=0.067).contains(&p),
                    "solo map {:?} freq {p:.4} out of expected ~0.0588 range",
                    m
                );
            }
        }
        for (fid, &fc) in fam_counts.iter().enumerate() {
            let fp = fc as f64 / total;
            assert!(
                (0.051..=0.067).contains(&fp),
                "family {fid} freq {fp:.4} out of expected ~0.0588 range"
            );
        }
    }

    #[test]
    fn ppo_collect_inc_aux_break_income_and_reset_guard_25maps() {
        let gd = game_data();
        let n = 16;
        let pool = MapId::ALL_25.to_vec();
        let weights = MapId::family_balanced_weights(&pool);
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20400001,
            num_threads: 4,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: pool,
            map_weights: weights,
            collect_inc_aux: true,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, n * 96, true, true);
        let init = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap()
        };
        assert_eq!(init.boot_cur_stats.as_ref().unwrap().len(), n * 6);
        assert!(init.boot_in_break_phase2.as_ref().unwrap().iter().all(|&x| x == 0));

        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut total_breaks = 0usize;
        let mut pos_inc_breaks = 0usize;
        let mut done_with_appeal = 0usize;
        for _ in 0..700 {
            let mut acts = Vec::with_capacity(n);
            for &cnt in bufs.counts.iter().take(n) {
                let c = cnt as usize;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                acts.push((rng as usize % c) as i32);
            }
            let meta = {
                let (mut sb, mut ob) = bufs.as_parts();
                env.step_and_encode_into(&acts, &mut sb, &mut ob, gd).unwrap()
            };
            let sbo = meta.step_break_occ.as_ref().unwrap();
            let sbi = meta.step_break_inc.as_ref().unwrap();
            let nbip = meta.next_boot_in_break_phase2.as_ref().unwrap();
            for i in 0..n {
                if sbo[i] > 0 {
                    total_breaks += sbo[i] as usize;
                    if sbi[i * 2] > 0.0 && sbi[i * 2 + 1] > 0.0 {
                        pos_inc_breaks += 1;
                    }
                }
                if meta.done[i] == 1 || meta.truncated[i] == 1 {
                    assert_eq!(nbip[i], 0, "reset_game MUST clear pre_break_money!");
                }
            }
            for &(_, fa) in &meta.final_aux {
                assert!(fa.final_appeal[0] >= 0 && fa.final_appeal[1] >= 0);
                done_with_appeal += 1;
            }
            if done_with_appeal >= 8 && total_breaks >= 20 {
                break;
            }
        }
        assert!(total_breaks >= 20, "expected >= 20 breaks across 25 maps, got {total_breaks}");
        assert!(pos_inc_breaks >= 15);
        assert!(done_with_appeal >= 8);
    }
}
