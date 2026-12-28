//! High-throughput pure-Rust Vectorized PPO Environment (`PpoVecEnv`) targeting
//! `>= 200k-500k dec/s` CPU `step + v18/packed encode` with zero per-step buffer allocation,
//! single-barrier fused Rayon execution, exact multi-frame `turn_gae` metadata,
//! `MAX_DECISIONS` truncation safety, `episode_id`-tagged `VsOpponent` delayed terminals,
//! idempotent `BufferTooSmall` retry safety, and full behavioral audit statistics.

use crate::eval_match::AuditSeatStats;
use arknova_core::data::GameData;
use arknova_core::engine;
use arknova_core::ids::{
    BuildingKind, CardType, MapId, Ruleset, PROMO_ALL, PROMO_ARCADE, PROMO_DICE_TOWER_2024,
};
use arknova_core::public_events::{self, PublicEvent};
use arknova_core::state::{ActionKey, Frame, GameConfig, GameState};
use arknova_encode::v17::{
    encode_batch_packed_as_seats_into, encode_batch_packed_into, EncodeConfig,
    PackedOptionBuffers, PackedStateBuffers,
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
    /// Encoder seat capacity (`2` for 2P-only legacy, `4` for Universal 2P/3P/4P).
    pub max_seats: usize,
    /// Sampling weights for `[2P, 3P, 4P]` (strictly no 1P solo!). Default `[1.0, 0.0, 0.0]`.
    pub player_count_probs: [f32; 3],
    /// Sampling weights for `[Marine+Draft, Marine+NoDraft, Base, PeacefulMix]`. Default `[1.0, 0.0, 0.0, 0.0]`.
    pub ruleset_probs: [f32; 4],
    /// Sampling weights for `[None, Arcade, DiceTower2024, All]`. Default `[0.0, 0.0, 0.0, 1.0]`.
    pub promo_probs: [f32; 4],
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
            max_seats: 2,
            player_count_probs: [1.0, 0.0, 0.0],
            ruleset_probs: [1.0, 0.0, 0.0, 0.0],
            promo_probs: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Dense game-end auxiliary supervision targets indexed by seat `[0..n_players]` (padded to 4).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalAuxTargets {
    pub final_vp: [i16; 4],
    pub final_appeal: [i16; 4],
    pub final_cons: [i16; 4],
    pub total_turns: u16,
    pub upgrades_mask: [u8; 4],
    pub base_proj_mask: [u8; 4],
    pub n_players: u8,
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
    pub n_players: u8,
    pub ruleset: u8,
    pub draft: bool,
    pub peaceful: bool,
    pub scores: Vec<i32>,
    pub winners: Vec<u8>,
    pub outcome_learner: f32,
    pub rank_learner: f32,
    pub decisions: u32,
    pub truncated: bool,
    pub seats: Vec<AuditSeatStats>,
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
    pub n_players: Vec<u8>,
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
    pub n_players: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
    pub boot_cur_stats: Option<Vec<i16>>,
    pub boot_in_break_phase2: Option<Vec<u8>>,
}

/// Metadata returned by `encode_multiseat_bootstrap_into` (per-seat state-only bootstrap for 2P/3P/4P).
#[derive(Clone, Debug)]
pub struct MultiSeatBootstrapMeta {
    pub n_rows: usize,
    pub pack_len: usize,
    pub row_slots: Vec<i32>,
    pub row_seats: Vec<u8>,
    pub n_envs: usize,
    pub actor: Vec<u8>,
    pub n_players: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
}

/// Step outcome metadata + newly encoded batch metadata returned by `step_and_encode_*`.
#[derive(Clone, Debug)]
pub struct StepMeta {
    // Outcomes of the `prev_n_l` learner actions that were just stepped:
    pub prev_slots: Vec<i32>,
    pub prev_actor: Vec<u8>,
    pub prev_n_players: Vec<u8>,
    pub prev_episode_id: Vec<u64>,
    pub done: Vec<u8>,
    pub truncated: Vec<u8>,
    pub outcome_actor: Vec<f32>,
    pub vp_margin_actor: Vec<f32>,
    /// Flattened `[prev_n_l * 4]` exact Zero-Sum Hybrid Rank outcomes for all seats on `done == 1`.
    pub outcome_all: Vec<f32>,
    /// Flattened `[prev_n_l * 4]` `VP_s - max_{j != s} VP_j` margins for all seats on `done == 1`.
    pub vp_margin_all: Vec<f32>,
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
    pub next_n_players: Vec<u8>,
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
    let n = state.n_players() as u32;
    let sum: u32 = state.players.iter().map(|pl| pl.turns_taken as u32).sum();
    // Normalized to 2-player-equivalent total turns so `turn_number / 2.0` is always avg turns/player.
    ((sum * 2) / n.max(1)) as i16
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

/// Exact Zero-Sum Hybrid Rank Score (`0.6 * first_place_zero_mean + 0.4 * linear_rank`)
/// matching official Ark Nova `(final_vp, projects_supported)` tiebreaking:
/// - 2P: `[+1.0, -1.0]` (sum 0.0)
/// - 3P: `[+1.0, -0.3, -0.7]` (sum 0.0)
/// - 4P: `[+1.0, -1/15, -5/15, -9/15]` (sum 0.0)
/// Ties average the occupied rank slots so the sum across all active seats is ALWAYS identically 0.0.
/// Also returns `vp_margin[s] = score[s] - max_{j != s} score[j]` and 1-indexed fractional `rank[s]`.
pub fn hybrid_rank_outcomes_and_margins(
    scores: &[i32],
    tiebreaks: &[u8],
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let n = scores.len();
    debug_assert!((2..=4).contains(&n));
    const SLOTS_2P: [f32; 2] = [1.0, -1.0];
    const SLOTS_3P: [f32; 3] = [1.0, -0.3, -0.7];
    const SLOTS_4P: [f32; 4] = [1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0];
    let slot_table: &[f32] = match n {
        2 => &SLOTS_2P,
        3 => &SLOTS_3P,
        4 => &SLOTS_4P,
        _ => unreachable!(),
    };

    let mut order: [usize; 4] = [0, 1, 2, 3];
    let ord = &mut order[..n];
    ord.sort_by(|&a, &b| {
        (scores[b], tiebreaks[b]).cmp(&(scores[a], tiebreaks[a]))
    });

    let mut outcomes = [0.0f32; 4];
    let mut ranks = [0.0f32; 4];
    let mut i = 0usize;
    while i < n {
        let key_i = (scores[ord[i]], tiebreaks[ord[i]]);
        let mut j = i + 1;
        while j < n && (scores[ord[j]], tiebreaks[ord[j]]) == key_i {
            j += 1;
        }
        let mut sum_s = 0.0f32;
        let mut sum_r = 0.0f32;
        for r in i..j {
            sum_s += slot_table[r];
            sum_r += (r + 1) as f32;
        }
        let cnt = (j - i) as f32;
        let avg_s = sum_s / cnt;
        let avg_r = sum_r / cnt;
        for r in i..j {
            outcomes[ord[r]] = avg_s;
            ranks[ord[r]] = avg_r;
        }
        i = j;
    }

    let mut margins = [0.0f32; 4];
    for s in 0..n {
        let best_other = (0..n)
            .filter(|&j| j != s)
            .map(|j| scores[j])
            .max()
            .unwrap_or(scores[s]);
        margins[s] = (scores[s] - best_other) as f32;
    }
    (outcomes, margins, ranks)
}

fn state_scores_and_tiebreaks(state: &GameState) -> ([i32; 4], [u8; 4], usize) {
    let n = state.n_players();
    let mut sc = [0i32; 4];
    let mut tb = [0u8; 4];
    for i in 0..n {
        sc[i] = state
            .scores
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or_else(|| state.players[i].victory_points());
        tb[i] = state.players[i].projects_supported() as u8;
    }
    (sc, tb, n)
}

fn extract_final_aux(state: &GameState) -> FinalAuxTargets {
    let (sc, _, n) = state_scores_and_tiebreaks(state);
    let mut final_vp = [0i16; 4];
    let mut final_appeal = [0i16; 4];
    let mut final_cons = [0i16; 4];
    let mut upgrades_mask = [0u8; 4];
    let mut base_proj_mask = [0u8; 4];
    let mut turns_sum = 0u32;
    for pi in 0..n {
        let pl = &state.players[pi];
        final_vp[pi] = sc[pi] as i16;
        final_appeal[pi] = pl.appeal as i16;
        final_cons[pi] = pl.conservation as i16;
        upgrades_mask[pi] = pl.upgraded;
        turns_sum += pl.turns_taken as u32;
        let mut mask = 0u8;
        for (bi, &bp_cid) in state.base_projects.iter().take(3).enumerate() {
            if state.is_marine() {
                if pl.support_history.iter().any(|(c, _, _)| *c == bp_cid) {
                    mask |= 1u8 << bi;
                }
            } else {
                let taken = state.project_tokens_of(bp_cid);
                if taken.iter().any(|o| matches!(o, Some(arknova_core::state::ProjectSlotOwner::Player(q)) if *q as usize == pi)) {
                    mask |= 1u8 << bi;
                }
            }
        }
        base_proj_mask[pi] = mask;
    }
    FinalAuxTargets {
        final_vp,
        final_appeal,
        final_cons,
        total_turns: ((turns_sum * 2) / (n.max(1) as u32)) as u16,
        upgrades_mask,
        base_proj_mask,
        n_players: n as u8,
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
            .as_ref()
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
#[allow(dead_code)]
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
    n_players: u8,
    episode_id: u64,
    done: u8,
    truncated: u8,
    outcome_actor: f32,
    vp_margin_actor: f32,
    outcome_all: [f32; 4],
    vp_margin_all: [f32; 4],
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

    #[inline]
    fn sample_cat(probs: &[f32], h: u64) -> usize {
        let tot: f32 = probs.iter().copied().filter(|&w| w > 0.0).sum();
        if tot <= 0.0 {
            return 0;
        }
        let u = (((h >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))) * tot;
        let mut acc = 0.0f32;
        for (i, &w) in probs.iter().enumerate() {
            acc += w.max(0.0);
            if u <= acc {
                return i;
            }
        }
        probs.len().saturating_sub(1)
    }

    fn build_game_config(
        slot_id: usize,
        game_seq: u64,
        mode: SlotMode,
        cfg: &PpoEnvConfig,
    ) -> GameConfig {
        let h_np = Self::mix_u64(
            cfg.base_seed
                ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (game_seq.wrapping_mul(0x632B_E59B_D9B4_E019)),
        );
        let max_p = cfg.max_seats.clamp(2, 4);
        let n_players = if max_p == 2 {
            2usize
        } else {
            (2 + Self::sample_cat(&cfg.player_count_probs, h_np)).min(max_p)
        };
        let h_rs = Self::mix_u64(h_np ^ 0xA076_1D64_78BD_642F);
        let rs_cat = Self::sample_cat(&cfg.ruleset_probs, h_rs);
        let (ruleset, marine_draft, peaceful) = match rs_cat {
            0 => (Ruleset::Marine, true, false),
            1 => (Ruleset::Marine, false, false),
            2 => (Ruleset::Base, false, false),
            _ => {
                // Peaceful mix: 50% Marine+Draft, 25% Marine+NoDraft, 25% Base
                let sub = (h_rs >> 20) & 3;
                match sub {
                    0 | 1 => (Ruleset::Marine, true, true),
                    2 => (Ruleset::Marine, false, true),
                    _ => (Ruleset::Base, false, true),
                }
            }
        };
        let h_pr = Self::mix_u64(h_rs ^ 0xE703_7ED1_A0B4_28DB);
        let promo_packs = match Self::sample_cat(&cfg.promo_probs, h_pr) {
            0 => 0u8,
            1 => PROMO_ARCADE,
            2 => PROMO_DICE_TOWER_2024,
            _ => PROMO_ALL,
        };
        let mut seat_maps = smallvec::SmallVec::<[MapId; 4]>::new();
        if n_players == 2 {
            let sm2 = Self::pick_seat_maps(slot_id, game_seq, mode, cfg);
            seat_maps.push(sm2[0]);
            seat_maps.push(sm2[1]);
        } else {
            let base_map = Self::pick_weighted_map(
                &cfg.map_pool,
                &cfg.map_weights,
                cfg.base_seed,
                slot_id,
                game_seq,
                0x2545_F491_4F6C_DD1D,
            )
            .unwrap_or_else(|| Self::pick_map(slot_id, game_seq, &cfg.map_pool));
            let h_as = Self::mix_u64(
                cfg.base_seed
                    ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ (game_seq.wrapping_mul(0xD1B5_4A32_D192_ED03)),
            );
            let u_as = ((h_as >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
            let asym = cfg.asym_selfplay_prob > 0.0 && cfg.map_pool.len() > 1 && u_as < cfg.asym_selfplay_prob;
            seat_maps.push(base_map);
            for s in 1..n_players {
                if asym {
                    let m = Self::pick_weighted_map(
                        &cfg.map_pool,
                        &cfg.map_weights,
                        cfg.base_seed ^ (s as u64).wrapping_mul(0x94D0_49BB_1331_11EB),
                        slot_id,
                        game_seq,
                        0xBF58_476D_1CE4_E5B9,
                    )
                    .unwrap_or_else(|| Self::pick_map(slot_id + s * 13, game_seq, &cfg.map_pool));
                    seat_maps.push(m);
                } else {
                    seat_maps.push(base_map);
                }
            }
        }
        GameConfig {
            n_players: n_players as u8,
            ruleset,
            marine_draft,
            peaceful,
            promo_packs,
            seat_maps,
            merge_effect_choices: false,
        }
    }

    fn new(
        slot_id: usize,
        n_envs: usize,
        mut mode: SlotMode,
        cfg: &PpoEnvConfig,
        data: &GameData,
    ) -> Self {
        let game_seq = 1u64;
        let game_seed = Self::derive_seed(cfg.base_seed, slot_id, game_seq);
        let gcfg = Self::build_game_config(slot_id, game_seq, mode, cfg);
        if let SlotMode::VsOpponent { ref mut learner_seat, .. } = mode {
            *learner_seat %= gcfg.n_players;
        }
        let mut state = engine::new_game_with_config(game_seed, &gcfg, data, cfg.use_py_rng);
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
        let (sc, tb, n) = state_scores_and_tiebreaks(&self.state);
        let scores = sc[..n].to_vec();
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
            } => (false, learner_seat.min((n - 1) as u8), opp_id),
        };
        let (outcome_learner, rank_learner) = if truncated || !self.state.over {
            (0.0, 0.0)
        } else {
            let (outs, _, rnks) = hybrid_rank_outcomes_and_margins(&sc[..n], &tb[..n]);
            (outs[learner_seat as usize], rnks[learner_seat as usize])
        };
        if self.audits.len() >= MAX_AUDITS_PER_SLOT {
            self.audits.remove(0);
        }
        let opp_seat = ((learner_seat as usize + 1) % n) as u8;
        let seats: Vec<AuditSeatStats> = (0..n)
            .map(|si| collect_audit_seat(&self.state, si, data))
            .collect();
        self.audits.push(PpoAuditGame {
            seed: self.game_seed,
            map_id: self.state.map_id_for(learner_seat),
            opp_map_id: self.state.map_id_for(opp_seat),
            episode_id: self.episode_id,
            is_selfplay,
            learner_seat,
            opp_id,
            n_players: n as u8,
            ruleset: u8::from(self.state.is_marine()),
            draft: self.state.draft_enabled,
            peaceful: self.state.peaceful,
            scores,
            winners,
            outcome_learner,
            rank_learner,
            decisions: self.game_decisions,
            truncated,
            seats,
        });
    }

    fn reset_game(&mut self, cfg: &PpoEnvConfig, data: &GameData) {
        self.game_seq += 1;
        self.episode_id = self.episode_id.wrapping_add(self.n_envs as u64);
        if let Some(nm) = self.next_mode.take() {
            self.mode = nm;
        }
        self.game_seed = Self::derive_seed(cfg.base_seed, self.slot_id, self.game_seq);
        let gcfg = Self::build_game_config(self.slot_id, self.game_seq, self.mode, cfg);
        if let SlotMode::VsOpponent {
            learner_seat,
            opp_id,
        } = self.mode
        {
            // Rotate seats cleanly across 0..n_players on every reset for exact seat symmetry!
            self.mode = SlotMode::VsOpponent {
                learner_seat: (learner_seat + 1) % gcfg.n_players,
                opp_id,
            };
        }
        let mut state =
            engine::new_game_with_config(self.game_seed, &gcfg, data, cfg.use_py_rng);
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
                        self.pre_break_money = Some([money[0], money[1]]);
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
        let n_p_u8 = self.state.n_players() as u8;
        let eff_max_decisions = (max_decisions.saturating_mul(n_p_u8 as u32)) / 2;
        let is_over = self.state.over;
        let is_trunc =
            !is_over && (tr.options.is_empty() || self.game_decisions >= eff_max_decisions);

        if was_policy == 0 {
            if is_over {
                let (sc, tb, n) = state_scores_and_tiebreaks(&self.state);
                let (outcome_all, vp_margin_all, _) =
                    hybrid_rank_outcomes_and_margins(&sc[..n], &tb[..n]);
                let outcome = outcome_all[actor as usize];
                let margin = vp_margin_all[actor as usize];
                let faux = extract_final_aux(&self.state);
                self.total_games += 1;
                self.push_audit(false, data);
                self.reset_game(cfg, data);
                SlotStepOutcome::Learner(LearnerStepOut {
                    slot_id: self.slot_id as i32,
                    actor,
                    n_players: n_p_u8,
                    episode_id: ep_id,
                    done: 1,
                    truncated: 0,
                    outcome_actor: outcome,
                    vp_margin_actor: margin,
                    outcome_all,
                    vp_margin_all,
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
                    n_players: n_p_u8,
                    episode_id: ep_id,
                    done: 0,
                    truncated: 1,
                    outcome_actor: 0.0,
                    vp_margin_actor: 0.0,
                    outcome_all: [0.0; 4],
                    vp_margin_all: [0.0; 4],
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
                    n_players: n_p_u8,
                    episode_id: ep_id,
                    done: 0,
                    truncated: 0,
                    outcome_actor: 0.0,
                    vp_margin_actor: 0.0,
                    outcome_all: [0.0; 4],
                    vp_margin_all: [0.0; 4],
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
                    let (sc, tb, n) = state_scores_and_tiebreaks(&self.state);
                    let (outcome_all, vp_margin_all, _) =
                        hybrid_rank_outcomes_and_margins(&sc[..n], &tb[..n]);
                    Some(DelayedTerminal {
                        slot_id: self.slot_id as i32,
                        episode_id: ep_id,
                        learner_seat,
                        outcome_learner: outcome_all[learner_seat as usize],
                        vp_margin_learner: vp_margin_all[learner_seat as usize],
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
            max_seats: self.cfg.max_seats,
            privileged: self.cfg.privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
            euclid_rel_seat: false,
        }
    }

    #[inline]
    fn opp_enc_cfg(&self) -> EncodeConfig {
        EncodeConfig {
            max_seats: self.cfg.max_seats,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
            euclid_rel_seat: false,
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
        let mut n_players = Vec::with_capacity(n_l);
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
            n_players.push(s.state.n_players() as u8);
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
            n_players,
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
        let mut n_players = Vec::with_capacity(n);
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
            n_players.push(s.state.n_players() as u8);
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
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            boot_cur_stats,
            boot_in_break_phase2,
        })
    }

    /// Exact multi-seat bootstrap encoder: encodes every learner-controlled seat `(slot, seat)`
    /// across all `n_envs` slots (all `0..n_p` seats for `SelfPlay`; `learner_seat` for `VsOpponent`),
    /// using canonical `Turn` context for non-acting seats.
    pub fn encode_multiseat_bootstrap_into(
        &self,
        state_buf: &mut PackedStateBuffers<'_>,
        data: &GameData,
    ) -> Result<MultiSeatBootstrapMeta, PpoError> {
        let cfg = self.learner_enc_cfg();
        let n = self.slots.len();
        let mut row_slots = Vec::with_capacity(n * 3);
        let mut row_seats = Vec::with_capacity(n * 3);
        let mut items: Vec<(&GameState, usize)> = Vec::with_capacity(n * 3);
        let mut actor = Vec::with_capacity(n);
        let mut n_players = Vec::with_capacity(n);
        let mut is_turn = Vec::with_capacity(n);
        let mut crossed_opp_turn = Vec::with_capacity(n);
        let mut episode_id = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);

        for (si, s) in self.slots.iter().enumerate() {
            let np = s.state.n_players();
            actor.push(engine::to_move(&s.state));
            n_players.push(np as u8);
            is_turn.push(is_turn_frame(&s.state));
            crossed_opp_turn.push(u8::from(s.crossed_opp_since_learner));
            episode_id.push(s.episode_id);
            turn_number.push(total_turn_number(&s.state));
            match s.mode {
                SlotMode::SelfPlay => {
                    for seat in 0..np {
                        row_slots.push(si as i32);
                        row_seats.push(seat as u8);
                        items.push((&s.state, seat));
                    }
                }
                SlotMode::VsOpponent { learner_seat, .. } => {
                    let ls = (learner_seat as usize).min(np - 1);
                    row_slots.push(si as i32);
                    row_seats.push(ls as u8);
                    items.push((&s.state, ls));
                }
            }
        }

        let res = self.pool.install(|| {
            encode_batch_packed_as_seats_into(&items, cfg, data, state_buf)
                .map_err(PpoError::BufferTooSmall)
        })?;

        Ok(MultiSeatBootstrapMeta {
            n_rows: res.batch_size,
            pack_len: res.pack_len,
            row_slots,
            row_seats,
            n_envs: n,
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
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
        let mut prev_n_players = Vec::with_capacity(cap_l);
        let mut prev_episode_id = Vec::with_capacity(cap_l);
        let mut done = Vec::with_capacity(cap_l);
        let mut truncated = Vec::with_capacity(cap_l);
        let mut outcome_actor = Vec::with_capacity(cap_l);
        let mut vp_margin_actor = Vec::with_capacity(cap_l);
        let mut outcome_all = Vec::with_capacity(cap_l * 4);
        let mut vp_margin_all = Vec::with_capacity(cap_l * 4);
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
                    prev_n_players.push(ls.n_players);
                    prev_episode_id.push(ls.episode_id);
                    done.push(ls.done);
                    truncated.push(ls.truncated);
                    outcome_actor.push(ls.outcome_actor);
                    vp_margin_actor.push(ls.vp_margin_actor);
                    outcome_all.extend_from_slice(&ls.outcome_all);
                    vp_margin_all.extend_from_slice(&ls.vp_margin_all);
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
        let mut next_n_players = Vec::with_capacity(n_l);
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
            next_n_players.push(s.state.n_players() as u8);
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
            prev_n_players,
            prev_episode_id,
            done,
            truncated,
            outcome_actor,
            vp_margin_actor,
            outcome_all,
            vp_margin_all,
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
            next_n_players,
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

    #[test]
    fn hybrid_rank_outcomes_zero_sum_and_exact_ties() {
        // 2P strict + tie
        let (o, m, r) = hybrid_rank_outcomes_and_margins(&[25, 10], &[2, 3]);
        assert_eq!(&o[..2], &[1.0, -1.0]);
        assert_eq!(&m[..2], &[15.0, -15.0]);
        assert_eq!(&r[..2], &[1.0, 2.0]);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[20, 20], &[2, 2]);
        assert_eq!(&o[..2], &[0.0, 0.0]);
        // 2P tie broken by projects_supported
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[20, 20], &[2, 4]);
        assert_eq!(&o[..2], &[-1.0, 1.0]);

        // 3P strict + 2-way ties + 3-way tie
        let (o, m, r) = hybrid_rank_outcomes_and_margins(&[10, 30, 20], &[1, 1, 1]);
        assert!((o[1] - 1.0).abs() < 1e-6);
        assert!((o[2] - (-0.3)).abs() < 1e-6);
        assert!((o[0] - (-0.7)).abs() < 1e-6);
        assert!((o[0] + o[1] + o[2]).abs() < 1e-6);
        assert_eq!(&m[..3], &[-20.0, 10.0, -10.0]);
        assert_eq!(&r[..3], &[3.0, 1.0, 2.0]);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[25, 25, 10], &[2, 2, 1]);
        assert!((o[0] - 0.35).abs() < 1e-6 && (o[1] - 0.35).abs() < 1e-6 && (o[2] - (-0.7)).abs() < 1e-6);
        assert!((o[0] + o[1] + o[2]).abs() < 1e-6);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[15, 15, 15], &[2, 2, 2]);
        assert!(o[0].abs() < 1e-6 && o[1].abs() < 1e-6 && o[2].abs() < 1e-6);

        // 4P strict + multi-way ties
        let (o, m, r) = hybrid_rank_outcomes_and_margins(&[40, 30, 20, 10], &[3, 2, 1, 0]);
        assert!((o[0] - 1.0).abs() < 1e-6);
        assert!((o[1] - (-1.0 / 15.0)).abs() < 1e-6);
        assert!((o[2] - (-5.0 / 15.0)).abs() < 1e-6);
        assert!((o[3] - (-9.0 / 15.0)).abs() < 1e-6);
        assert!((o[0] + o[1] + o[2] + o[3]).abs() < 1e-6);
        assert_eq!(&m[..4], &[10.0, -10.0, -20.0, -30.0]);
        assert_eq!(&r[..4], &[1.0, 2.0, 3.0, 4.0]);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[20, 20, 20, 5], &[1, 1, 1, 1]);
        assert!((o[0] + o[1] + o[2] + o[3]).abs() < 1e-6);
        assert!((o[3] - (-0.6)).abs() < 1e-6);
        assert!((o[0] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn universal_4p_base_marine_vec_env_and_multiseat_bootstrap() {
        let gd = arknova_core::data::game_data();
        let all25 = MapId::ALL_25.to_vec();
        let mw = vec![1.0f32; all25.len()];
        let cfg = PpoEnvConfig {
            n_envs: 24,
            base_seed: 20269901,
            num_threads: 4,
            v18_housing: true,
            privileged: false,
            pool_fraction: 0.25,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: all25,
            map_weights: mw,
            opp_map_pool: Vec::new(),
            opp_map_weights: Vec::new(),
            asym_selfplay_prob: 0.30,
            collect_inc_aux: false,
            max_seats: 4,
            player_count_probs: [0.40, 0.30, 0.30],
            ruleset_probs: [0.55, 0.15, 0.20, 0.10],
            promo_probs: [0.25, 0.15, 0.15, 0.45],
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let enc_cfg = env.learner_enc_cfg();
        assert_eq!(enc_cfg.max_seats, 4);

        let max_b = 24 * 4;
        let max_m = 24 * 512;
        let max_pk = enc_cfg.n_set_slots();
        let make_sbuf = |cap: usize| -> (
            Vec<f32>, Vec<i16>, Vec<i16>, Vec<f32>, Vec<u8>, Vec<u8>, Vec<i16>,
            Vec<i16>, Vec<f32>, Vec<f32>,
        ) {
            (
                vec![0.0; cap * enc_cfg.total_scalars()],
                vec![0; cap * 2],
                vec![0; cap * max_pk],
                vec![0.0; cap * max_pk * enc_cfg.set_extra_stride()],
                vec![0; cap * max_pk],
                vec![0; cap * enc_cfg.max_seats * arknova_encode::N_CELLS * enc_cfg.cell_feature_stride()],
                vec![0; cap * enc_cfg.max_seats],
                vec![0; cap * 38],
                vec![0.0; cap * 38],
                vec![0.0; cap * 21],
            )
        };
        let make_obuf = |cap_b: usize, cap_m: usize| -> (
            Vec<i16>, Vec<i16>, Vec<f32>, Vec<u8>, Vec<i16>, Vec<u8>, Vec<i32>, Vec<i32>,
        ) {
            (
                vec![0; cap_m * 3],
                vec![0; cap_m * 5],
                vec![0.0; cap_m * 15],
                vec![0; cap_m * 5],
                vec![0; cap_m * 5],
                vec![0; cap_m],
                vec![0; cap_b],
                vec![0; cap_m],
            )
        };

        let mut lb = make_sbuf(24);
        let mut lo = make_obuf(24, max_m);
        let mut ob = make_sbuf(24);
        let mut oo = make_obuf(24, max_m);
        let mut bb = make_sbuf(max_b);

        {
            let mut lsb = PackedStateBuffers {
                scalars: &mut lb.0, context: &mut lb.1, packed_card_ids: &mut lb.2,
                packed_set_extras: &mut lb.3, packed_slot_kind: &mut lb.4,
                maps_dyn: &mut lb.5, maps_bid: &mut lb.6,
                priv_sets: Some(&mut lb.7), priv_positions: Some(&mut lb.8), priv_scalars: Some(&mut lb.9),
            };
            let mut lob = PackedOptionBuffers {
                option_words: &mut lo.0, option_cards: &mut lo.1, option_numbers: &mut lo.2,
                option_cell_ids: &mut lo.3, option_packed_slots: &mut lo.4, option_build_cat: &mut lo.5,
                counts: &mut lo.6, owner: &mut lo.7,
            };
            let mut osb = PackedStateBuffers {
                scalars: &mut ob.0, context: &mut ob.1, packed_card_ids: &mut ob.2,
                packed_set_extras: &mut ob.3, packed_slot_kind: &mut ob.4,
                maps_dyn: &mut ob.5, maps_bid: &mut ob.6,
                priv_sets: None, priv_positions: None, priv_scalars: None,
            };
            let mut oob = PackedOptionBuffers {
                option_words: &mut oo.0, option_cards: &mut oo.1, option_numbers: &mut oo.2,
                option_cell_ids: &mut oo.3, option_packed_slots: &mut oo.4, option_build_cat: &mut oo.5,
                counts: &mut oo.6, owner: &mut oo.7,
            };
            let init = env.encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd).unwrap();
            assert_eq!(init.n_l + init.n_o, 24);
        }

        // Step 60 ticks and verify multi-seat bootstrap & zero-sum done outcomes!
        let mut saw_2p = false;
        let mut saw_3p = false;
        let mut saw_4p = false;
        for step in 0..120 {
            let nl = env.num_learner_slots();
            let no = env.num_opp_slots();
            let la: Vec<i32> = (0..nl).map(|i| ((step + i) as i32) % lo.6[i].max(1)).collect();
            let oa: Vec<i32> = (0..no).map(|i| ((step + i) as i32) % oo.6[i].max(1)).collect();
            let mut lsb = PackedStateBuffers {
                scalars: &mut lb.0, context: &mut lb.1, packed_card_ids: &mut lb.2,
                packed_set_extras: &mut lb.3, packed_slot_kind: &mut lb.4,
                maps_dyn: &mut lb.5, maps_bid: &mut lb.6,
                priv_sets: Some(&mut lb.7), priv_positions: Some(&mut lb.8), priv_scalars: Some(&mut lb.9),
            };
            let mut lob = PackedOptionBuffers {
                option_words: &mut lo.0, option_cards: &mut lo.1, option_numbers: &mut lo.2,
                option_cell_ids: &mut lo.3, option_packed_slots: &mut lo.4, option_build_cat: &mut lo.5,
                counts: &mut lo.6, owner: &mut lo.7,
            };
            let mut osb = PackedStateBuffers {
                scalars: &mut ob.0, context: &mut ob.1, packed_card_ids: &mut ob.2,
                packed_set_extras: &mut ob.3, packed_slot_kind: &mut ob.4,
                maps_dyn: &mut ob.5, maps_bid: &mut ob.6,
                priv_sets: None, priv_positions: None, priv_scalars: None,
            };
            let mut oob = PackedOptionBuffers {
                option_words: &mut oo.0, option_cards: &mut oo.1, option_numbers: &mut oo.2,
                option_cell_ids: &mut oo.3, option_packed_slots: &mut oo.4, option_build_cat: &mut oo.5,
                counts: &mut oo.6, owner: &mut oo.7,
            };
            let sm = env
                .step_and_encode_dual_into(&la, &oa, &mut lsb, &mut lob, &mut osb, &mut oob, gd)
                .unwrap();
            for &np in &sm.next_n_players {
                if np == 2 { saw_2p = true; }
                if np == 3 { saw_3p = true; }
                if np == 4 { saw_4p = true; }
            }
        }
        assert!(saw_2p && saw_3p && saw_4p, "expected 2P/3P/4P mix!");

        let mut bsb = PackedStateBuffers {
            scalars: &mut bb.0, context: &mut bb.1, packed_card_ids: &mut bb.2,
            packed_set_extras: &mut bb.3, packed_slot_kind: &mut bb.4,
            maps_dyn: &mut bb.5, maps_bid: &mut bb.6,
            priv_sets: Some(&mut bb.7), priv_positions: Some(&mut bb.8), priv_scalars: Some(&mut bb.9),
        };
        let bm = env.encode_multiseat_bootstrap_into(&mut bsb, gd).unwrap();
        assert!(bm.n_rows > 24 && bm.n_rows <= 24 * 4);
        assert_eq!(bm.row_slots.len(), bm.n_rows);
        assert_eq!(bm.row_seats.len(), bm.n_rows);
    }
}
