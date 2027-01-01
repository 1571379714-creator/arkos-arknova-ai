//! High-throughput pure-Rust Universal Vectorized PPO Environment (`PpoVecEnv`) for
//! Arkos 2.2 Universal (`2P / 3P / 4P` x `Base / Marine` x `Draft / NoDraft` x `Standard / Peaceful` x `25 Maps`).
//!
//! Features:
//! - Native `enc_v21u` 3-slab learner encoding (`encode_initial_v21`, `step_and_encode_v21`,
//!   `encode_all_for_bootstrap_v21`, `encode_multiseat_bootstrap_v21`) alongside zero-regression
//!   packed `v18` (`max_seats = 2 | 4`) paths
//! - Multi-generation isolated opponent pools (`encoder_version ∈ {18, 21}`, strictly `privileged = false`)
//! - Exact Zero-Sum Hybrid Rank outcomes & 4-seat `FinalAuxTargets` + `outcome_all` / `vp_margin_all`
//! - Sidecar `PublicHistoryTracker` (zero-clone `PublicPreSnap`) + `PublicKnowledgeTracker`
//! - Turn-Stratified 2D `(turn_stratum, map_id)` `TTL = 1` RGSC counterfactual restarts
//! - RT-62 symmetric simultaneous opening/discard frame order randomization (`2..=4` seats)

use crate::eval_match::AuditSeatStats;
use crate::rgsc_buffer::{
    is_deterministic_transition, is_rgsc_candidate_step, rng_uniform_f32, RgscBuffer, RgscStats,
};
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{
    BuildingKind, CardType, MapId, Ruleset, MAX_PLAYERS, PROMO_ALL, PROMO_ARCADE,
    PROMO_DICE_TOWER_2024,
};
use arknova_core::public_events::{self, PublicEvent, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameConfig, GameState};
use arknova_encode::public_history::opp_primary_idx;
use arknova_encode::v17::{
    encode_batch, encode_batch_packed_as_seats_into, encode_batch_packed_into, EncodeConfig,
    EncodedBatch, PackedOptionBuffers, PackedStateBuffers,
};
use arknova_encode::v21::{
    encode_batch_v21_slabs, encode_batch_v21_slabs_as_seats, EncodedBatchV21Slabs,
};
use rayon::prelude::*;

/// Per-slot policy control mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotMode {
    /// All seats `0..n_players` are controlled by the learner (`policy_id = 0`).
    SelfPlay,
    /// `learner_seat` (`0..n_players`) is controlled by learner (`0`); all other seats use `opp_id >= 1`.
    /// `opp_snap_id` records the active opponent snapshot generation stamped when the episode started.
    VsOpponent {
        learner_seat: u8,
        opp_id: u8,
        opp_snap_id: u32,
    },
}

/// Contiguous encoded slice metadata for one opponent group (`opp_id >= 1`) inside `opp_buf`.
/// Within `[m_start..m_end)`, `option_owner` is group-local 0-based (`0..(n_end - n_start)`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OppGroupSlice {
    pub opp_id: u8,
    pub n_start: usize,
    pub n_end: usize,
    pub m_start: usize,
    pub m_end: usize,
}

/// Strictly isolated per-generation opponent batch (ALWAYS `privileged = false`).
pub enum OppGroupBatch {
    V18(EncodedBatch),
    V21(EncodedBatchV21Slabs),
}

/// One opponent group's isolated encoded batch inside Universal (`v18 / v21`) rollout.
pub struct OppEncodedGroup {
    pub opp_id: u8,
    pub encoder_version: u8,
    pub slot_indices: Vec<i32>,
    pub n_states: usize,
    pub n_options: usize,
    pub batch: OppGroupBatch,
}

/// Combined output of `PpoVecEnv::encode_initial_v21`.
pub struct V21InitialOutput {
    pub learner_batch: EncodedBatchV21Slabs,
    pub opp_groups: Vec<OppEncodedGroup>,
    pub meta: InitialEncodeMeta,
}

/// Combined output of `PpoVecEnv::step_and_encode_v21`.
pub struct V21StepOutput {
    pub learner_batch: EncodedBatchV21Slabs,
    pub opp_groups: Vec<OppEncodedGroup>,
    pub meta: StepMeta,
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
    /// Maps excluded from asymmetric self-play (forced 100% mirror, never sampled as distinct seat map).
    pub asym_excluded_maps: Vec<MapId>,
    /// Opt-in Track #4 realized break-income & development-potential auxiliary target capture.
    pub collect_inc_aux: bool,
    /// Encoder seat capacity (`2` for 2P-only legacy, `4` for Universal 2P/3P/4P).
    pub max_seats: usize,
    /// Sampling weights for `[2P, 3P, 4P]` (strictly no 1P solo!). Default `[1.0, 0.0, 0.0]`.
    pub player_count_probs: [f32; 3],
    /// Sampling weights for `[Marine+Draft, Marine+NoDraft, Base, PeacefulMix]`. Default `[1.0, 0.0, 0.0, 0.0]`.
    pub ruleset_probs: [f32; 4],
    /// Sampling weights for `[None, Arcade, DiceTower2024, All]`. Default `[0.0, 0.0, 0.0, 1.0]`.
    pub promo_probs: [f32; 4],
    /// `Turn-stratified TTL=1 RGSC` counterfactual restart probability (`0.0` = OFF).
    pub rgsc_restart_prob: f32,
    /// Minimum per-player turn number (`players[actor].turns_taken`, inclusive) eligible for PRB capture.
    pub rgsc_min_turn: u16,
    /// Maximum per-player turn number (`players[actor].turns_taken`, inclusive) eligible for PRB capture.
    pub rgsc_max_turn: u16,
    /// Maximum PRB entry capacity (`TTL = 1` single-pop eviction).
    pub rgsc_max_buf: usize,
    /// Opt-in public action history + opponent next-turn action target capture (auto-on when `enc_v21=true`).
    pub collect_history: bool,
    /// Gate RGSC midgame restarts strictly to `SelfPlay` slots (`true` default).
    pub rgsc_selfplay_only: bool,
    /// RT-62: randomize simultaneous-frame submission order (`action_draft`, `setup_keep`,
    /// `discard_hand`, `discard_final`) across active seats so all commit orders are learned symmetrically.
    pub randomize_simultaneous_order: bool,
    /// Opt-in Arkos 2.2 Universal native `enc_v21u` 3-slab learner encoding (`false` default).
    pub enc_v21: bool,
}

impl PpoEnvConfig {
    #[inline]
    pub fn rgsc_enabled(&self) -> bool {
        self.rgsc_restart_prob > 0.0
    }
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
            asym_excluded_maps: Vec::new(),
            collect_inc_aux: false,
            max_seats: 2,
            player_count_probs: [1.0, 0.0, 0.0],
            ruleset_probs: [1.0, 0.0, 0.0, 0.0],
            promo_probs: [0.0, 0.0, 0.0, 1.0],
            rgsc_restart_prob: 0.0,
            rgsc_min_turn: 12,
            rgsc_max_turn: 30,
            rgsc_max_buf: 16384,
            collect_history: false,
            rgsc_selfplay_only: true,
            randomize_simultaneous_order: true,
            enc_v21: false,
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

/// Opponent `Frame::Turn` action event occurring during an opponent step in a `VsOpponent` slot
/// while `collect_history == true` and the learner has an open step in that episode.
#[derive(Copy, Clone, Debug)]
pub struct OppTurnEvent {
    pub slot_id: i32,
    pub episode_id: u64,
    pub actor: u8,
    /// `0..=4` for `ActionKey::Act { action, .. }`, `-2` for `ActionKey::XToken(_)`.
    pub action_kind: i8,
}

/// Exact reverse-scan computation of `opp_next_turn_action[0..T]` across BOTH `SelfPlay` and
/// `VsOpponent` slots with ZERO off-by-one and ZERO cross-episode bleed.
pub fn compute_opp_next_turn_targets(
    slot_id: &[i32],
    episode_id: &[u64],
    actor: &[u8],
    done: &[u8],
    truncated: &[u8],
    step_turn_action: &[i8],
    opp_turn_after: &[i8],
) -> Vec<i8> {
    let n = slot_id.len();
    assert_eq!(episode_id.len(), n);
    assert_eq!(actor.len(), n);
    assert_eq!(done.len(), n);
    assert_eq!(truncated.len(), n);
    assert_eq!(step_turn_action.len(), n);
    assert_eq!(opp_turn_after.len(), n);
    let mut out = vec![-1i8; n];
    if n == 0 {
        return out;
    }
    let max_slot = slot_id.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut next_turn = vec![[-1i8; 2]; max_slot + 1];
    let mut cur_ep = vec![u64::MAX; max_slot + 1];

    for t in (0..n).rev() {
        let sl = slot_id[t];
        if sl < 0 {
            continue;
        }
        let s = sl as usize;
        let ep = episode_id[t];
        if cur_ep[s] != ep {
            cur_ep[s] = ep;
            next_turn[s] = [-1, -1];
        }
        if done[t] != 0 || truncated[t] != 0 {
            next_turn[s] = [-1, -1];
        }
        let a = (actor[t] as usize).min(1);
        let opp = 1 - a;
        let ota = opp_turn_after[t];
        if ota != -1 {
            next_turn[s][opp] = ota;
        }
        let raw = next_turn[s][opp];
        out[t] = if (0..=4).contains(&raw) { raw } else { -1 };
        let sta = step_turn_action[t];
        if sta != -1 {
            next_turn[s][a] = sta;
        }
    }
    out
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
    pub opp_snap_id: u32,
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
    pub is_rgsc_restart: bool,
    pub rgsc_start_turn: u16,
    pub t10_appeal: Vec<i16>,
    pub t10_cons: Vec<i16>,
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

/// Metadata returned by `encode_initial_into` / `encode_initial_v21`.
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
    pub opp_groups: Vec<OppGroupSlice>,
    pub actor: Vec<u8>,
    pub n_players: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
    pub is_rgsc_restart: Vec<u8>,
    pub pub_history: Option<Vec<f32>>,
    pub opp_pub_history: Option<Vec<f32>>,
    pub boot_cur_stats: Option<Vec<i16>>,
    pub boot_in_break_phase2: Option<Vec<u8>>,
}

/// Metadata returned by `encode_all_for_bootstrap_into` / `encode_all_for_bootstrap_v21`.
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
    pub pub_history: Option<Vec<f32>>,
    pub boot_cur_stats: Option<Vec<i16>>,
    pub boot_in_break_phase2: Option<Vec<u8>>,
}

/// Metadata returned by `encode_multiseat_bootstrap_into` / `encode_multiseat_bootstrap_v21`.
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
    pub step_pub_history: Option<Vec<f32>>,
    pub step_turn_action: Option<Vec<i8>>,
    pub step_forced_opp_turn: Option<Vec<i8>>,
    pub opp_turn_events: Vec<OppTurnEvent>,
    // Newly encoded batch info (`next` state metadata):
    pub n_l: usize,
    pub m_l: usize,
    pub pack_l: usize,
    pub n_o: usize,
    pub m_o: usize,
    pub pack_o: usize,
    pub learner_slots: Vec<i32>,
    pub opp_slots: Vec<i32>,
    pub opp_groups: Vec<OppGroupSlice>,
    pub next_actor: Vec<u8>,
    pub next_n_players: Vec<u8>,
    pub next_is_turn: Vec<u8>,
    pub next_crossed_opp_turn: Vec<u8>,
    pub next_episode_id: Vec<u64>,
    pub next_turn_number: Vec<i16>,
    pub next_is_rgsc_restart: Vec<u8>,
    pub next_pub_history: Option<Vec<f32>>,
    pub next_opp_pub_history: Option<Vec<f32>>,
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

#[inline]
fn classify_turn_action(state: &GameState, chosen: &ActionKey) -> i8 {
    if !matches!(state.stack.last(), Some(Frame::Turn { .. })) {
        return -1;
    }
    match *chosen {
        ActionKey::Act { action, .. } => action.idx() as i8,
        ActionKey::XToken(_) => -2,
        _ => -1,
    }
}

struct ForcedTrace {
    options: Vec<ActionKey>,
    crossed_opp_turn: bool,
    forced_turn_by_seat: [i8; MAX_PLAYERS],
}

/// Auto-advance forced 1-option frames while tracking whether any opponent frame was crossed.
fn advance_forced_tracked(state: &mut GameState, prev_actor: u8, data: &GameData) -> ForcedTrace {
    advance_forced_tracked_with_history(state, prev_actor, None, data)
}

fn advance_forced_tracked_with_history(
    state: &mut GameState,
    prev_actor: u8,
    mut history: Option<&mut PublicHistoryTracker>,
    data: &GameData,
) -> ForcedTrace {
    let mut crossed_opp_turn = false;
    let mut forced_turn_by_seat = [-1i8; MAX_PLAYERS];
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
                forced_turn_by_seat,
            };
        }
        let opt = &opts[0];
        if let Some(ref mut hist) = history {
            let ta = classify_turn_action(state, opt);
            let s = (cur_actor as usize).min(MAX_PLAYERS - 1);
            if ta != -1 && forced_turn_by_seat[s] == -1 {
                forced_turn_by_seat[s] = ta;
            }
            let snap = PublicPreSnap::capture(state, cur_actor);
            engine::step_trusted(state, opt, data);
            hist.record_public_action_snap(cur_actor, &snap, opt, state, data);
        } else {
            engine::step_trusted(state, opt, data);
        }
    }
    ForcedTrace {
        options: Vec::new(),
        crossed_opp_turn,
        forced_turn_by_seat,
    }
}

/// Exact Zero-Sum Hybrid Rank Score (`0.6 * first_place_zero_mean + 0.4 * linear_rank`)
/// matching official Ark Nova `(final_vp, projects_supported)` tiebreaking:
/// - 2P: `[+1.0, -1.0]` (sum 0.0)
/// - 3P: `[+1.0, -0.3, -0.7]` (sum 0.0)
/// - 4P: `[+1.0, -1/15, -5/15, -9/15]` (sum 0.0)
///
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
    ord.sort_by(|&a, &b| (scores[b], tiebreaks[b]).cmp(&(scores[a], tiebreaks[a])));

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
        for (off, &slot_val) in slot_table[i..j].iter().enumerate() {
            sum_s += slot_val;
            sum_r += (i + off + 1) as f32;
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
                if taken.iter().any(|o| {
                    matches!(o, Some(arknova_core::state::ProjectSlotOwner::Player(q)) if *q as usize == pi)
                }) {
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
fn is_simultaneous_kind(kind: &str) -> bool {
    matches!(
        kind,
        "action_draft" | "setup_keep" | "discard_hand" | "discard_final"
    )
}

/// Count how many consecutive distinct-player simultaneous frames sit on top of `state.stack` (`0` or `2..=n_p`).
#[inline]
fn simultaneous_top_run_len(state: &GameState) -> usize {
    let n = state.stack.len();
    if state.over || n < 2 {
        return 0;
    }
    let top = &state.stack[n - 1];
    let tk = top.kind_str();
    if !is_simultaneous_kind(tk) {
        return 0;
    }
    let mut seen_mask = 1u8 << top.player();
    let mut run = 1usize;
    while run < n && run < state.n_players() {
        let f = &state.stack[n - 1 - run];
        if f.kind_str() != tk {
            break;
        }
        let bit = 1u8 << f.player();
        if (seen_mask & bit) != 0 {
            break;
        }
        seen_mask |= bit;
        run += 1;
    }
    if run >= 2 {
        run
    } else {
        0
    }
}

#[inline]
fn fresh_knowledge(n_players: u8) -> Vec<PublicKnowledgeTracker> {
    (0..n_players)
        .map(|s| PublicKnowledgeTracker::new_for_players(s, n_players))
        .collect()
}

struct RgscPending {
    episode_id: u64,
    actor: u8,
    v_prev: f32,
    turn: u16,
    pre_state: GameState,
    pre_history: PublicHistoryTracker,
    pre_knowledge: Vec<PublicKnowledgeTracker>,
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
    crossed_opp_since_learner: bool,
    pre_break_money: Option<[i32; 2]>,
    history: PublicHistoryTracker,
    knowledge: Vec<PublicKnowledgeTracker>,
    sim_block_active: bool,
    is_rgsc_restart: bool,
    rgsc_start_turn: u16,
    t10_done: [bool; MAX_PLAYERS],
    t10_recorded: bool,
    t10_appeal: [i16; MAX_PLAYERS],
    t10_cons: [i16; MAX_PLAYERS],
    rgsc_cur_v_world: Option<(u64, u8, f32)>,
    rgsc_pending: Option<RgscPending>,
    needs_rgsc_reset: bool,
    rgsc_det_skipped_rng: u64,
    rgsc_restarts: u64,
    turn0_resets: u64,
    rgsc_restart_turn_sum: u64,
    turn0_t10_games: u64,
    turn0_t10_seats: u64,
    turn0_t10_appeal_sum: i64,
    turn0_t10_cons_sum: i64,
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
    pub_history: Option<[f32; PUB_HISTORY_DIM]>,
    turn_action: i8,
    forced_opp_turn: i8,
}

enum SlotStepOutcome {
    Learner(Box<LearnerStepOut>),
    Opp {
        delayed: Option<DelayedTerminal>,
        opp_break: Option<OppBreakEvent>,
        opp_turn: Option<OppTurnEvent>,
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
                if cfg.asym_selfplay_prob > 0.0
                    && cfg.map_pool.len() > 1
                    && !cfg.asym_excluded_maps.contains(&base_map)
                {
                    let eligible_cnt = cfg
                        .map_pool
                        .iter()
                        .filter(|m| **m != base_map && !cfg.asym_excluded_maps.contains(m))
                        .count();
                    if eligible_cnt > 0 {
                        let h1 = Self::mix_u64(
                            cfg.base_seed
                                ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                ^ (game_seq.wrapping_mul(0xD1B5_4A32_D192_ED03)),
                        );
                        let u = ((h1 >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                        if u < cfg.asym_selfplay_prob {
                            if cfg.map_weights.len() == cfg.map_pool.len() {
                                for k in 0u64..16 {
                                    if let Some(m1) = Self::pick_weighted_map(
                                        &cfg.map_pool,
                                        &cfg.map_weights,
                                        cfg.base_seed ^ k.wrapping_mul(0x94D0_49BB_1331_11EB),
                                        slot_id,
                                        game_seq,
                                        0xBF58_476D_1CE4_E5B9,
                                    ) {
                                        if m1 != base_map && !cfg.asym_excluded_maps.contains(&m1) {
                                            return [base_map, m1];
                                        }
                                    }
                                }
                            }
                            let h2 = Self::mix_u64(h1 ^ 0xA076_1D64_78BD_642F);
                            let pick_ord = (h2 as usize) % eligible_cnt;
                            let m1 = cfg
                                .map_pool
                                .iter()
                                .copied()
                                .filter(|m| *m != base_map && !cfg.asym_excluded_maps.contains(m))
                                .nth(pick_ord)
                                .unwrap();
                            return [base_map, m1];
                        }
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
            let asym = cfg.asym_selfplay_prob > 0.0
                && cfg.map_pool.len() > 1
                && !cfg.asym_excluded_maps.contains(&base_map)
                && u_as < cfg.asym_selfplay_prob;
            seat_maps.push(base_map);
            for s in 1..n_players {
                if asym {
                    let mut picked = None;
                    for k in 0u64..8 {
                        if let Some(m) = Self::pick_weighted_map(
                            &cfg.map_pool,
                            &cfg.map_weights,
                            cfg.base_seed ^ ((s as u64) * 17 + k).wrapping_mul(0x94D0_49BB_1331_11EB),
                            slot_id,
                            game_seq,
                            0xBF58_476D_1CE4_E5B9,
                        ) {
                            if !cfg.asym_excluded_maps.contains(&m) {
                                picked = Some(m);
                                break;
                            }
                        }
                    }
                    let m = picked.unwrap_or_else(|| {
                        Self::pick_map(slot_id + s * 13, game_seq, &cfg.map_pool)
                    });
                    seat_maps.push(if cfg.asym_excluded_maps.contains(&m) {
                        base_map
                    } else {
                        m
                    });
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

    /// RT-62: on fresh entry into a simultaneous block (`action_draft`, `setup_keep`,
    /// `discard_hand`, `discard_final`), randomly permute the top simultaneous seat frames (`2..=n_p`)
    /// so all submission orders are sampled symmetrically (bit-exact 50/50 swap on 2P).
    fn apply_simultaneous_order_flip(&mut self, cfg: &PpoEnvConfig, data: &GameData) {
        let run = simultaneous_top_run_len(&self.state);
        if run < 2 {
            self.sim_block_active = false;
            return;
        }
        if self.sim_block_active {
            return;
        }
        self.sim_block_active = true;
        if !cfg.randomize_simultaneous_order {
            return;
        }
        let mut h = Self::mix_u64(
            cfg.base_seed
                ^ ((self.slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (self.game_seq.wrapping_mul(0xD1B5_4A32_D192_ED03))
                ^ ((self.game_decisions as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((self.state.stack.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
        );
        let n = self.state.stack.len();
        let base = n - run;
        let mut changed = false;
        if run == 2 {
            if (h & 1) == 1 {
                self.state.stack.swap(n - 1, n - 2);
                changed = true;
            }
        } else {
            for i in (1..run).rev() {
                h = Self::mix_u64(h ^ (i as u64));
                let j = (h as usize) % (i + 1);
                if i != j {
                    self.state.stack.swap(base + i, base + j);
                    changed = true;
                }
            }
        }
        if changed {
            let actor = engine::to_move(&self.state);
            let tr = if cfg.rgsc_enabled() {
                let (tr, evs) = public_events::capture_public_events_ret(|| {
                    advance_forced_tracked_with_history(
                        &mut self.state,
                        actor,
                        if cfg.collect_history {
                            Some(&mut self.history)
                        } else {
                            None
                        },
                        data,
                    )
                });
                for tk in &mut self.knowledge {
                    tk.observe_all(&evs);
                }
                tr
            } else if cfg.collect_history {
                advance_forced_tracked_with_history(
                    &mut self.state,
                    actor,
                    Some(&mut self.history),
                    data,
                )
            } else {
                advance_forced_tracked(&mut self.state, actor, data)
            };
            self.options = tr.options;
            if simultaneous_top_run_len(&self.state) < 2 {
                self.sim_block_active = false;
            }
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
        if let SlotMode::VsOpponent {
            ref mut learner_seat,
            ..
        } = mode
        {
            *learner_seat %= gcfg.n_players;
        }
        let mut state = engine::new_game_with_config(game_seed, &gcfg, data, cfg.use_py_rng);
        let mut history = PublicHistoryTracker::new();
        let mut knowledge = fresh_knowledge(gcfg.n_players);
        let actor0 = engine::to_move(&state);
        let tr = if cfg.rgsc_enabled() {
            let (tr, evs) = public_events::capture_public_events_ret(|| {
                advance_forced_tracked_with_history(
                    &mut state,
                    actor0,
                    if cfg.collect_history {
                        Some(&mut history)
                    } else {
                        None
                    },
                    data,
                )
            });
            for tk in &mut knowledge {
                tk.observe_all(&evs);
            }
            tr
        } else if cfg.collect_history {
            advance_forced_tracked_with_history(&mut state, actor0, Some(&mut history), data)
        } else {
            advance_forced_tracked(&mut state, actor0, data)
        };
        let mut sl = Self {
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
            history,
            knowledge,
            sim_block_active: false,
            is_rgsc_restart: false,
            rgsc_start_turn: 0,
            t10_done: [false; MAX_PLAYERS],
            t10_recorded: false,
            t10_appeal: [0; MAX_PLAYERS],
            t10_cons: [0; MAX_PLAYERS],
            rgsc_cur_v_world: None,
            rgsc_pending: None,
            needs_rgsc_reset: false,
            rgsc_det_skipped_rng: 0,
            rgsc_restarts: 0,
            turn0_resets: 0,
            rgsc_restart_turn_sum: 0,
            turn0_t10_games: 0,
            turn0_t10_seats: 0,
            turn0_t10_appeal_sum: 0,
            turn0_t10_cons_sum: 0,
            total_decisions: 0,
            total_learner_decisions: 0,
            total_opp_decisions: 0,
            total_games: 0,
            truncated_games: 0,
            audits: Vec::new(),
        };
        sl.apply_simultaneous_order_flip(cfg, data);
        sl
    }

    #[inline]
    fn next_episode_is_selfplay(&self) -> bool {
        matches!(self.next_mode.unwrap_or(self.mode), SlotMode::SelfPlay)
    }

    #[inline]
    fn active_policy(&self) -> u8 {
        let actor = engine::to_move(&self.state);
        match self.mode {
            SlotMode::SelfPlay => 0,
            SlotMode::VsOpponent {
                learner_seat,
                opp_id,
                ..
            } => {
                let ls = learner_seat.min((self.state.n_players() - 1) as u8);
                if actor == ls {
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
        let (is_selfplay, learner_seat, opp_id, opp_snap_id) = match self.mode {
            SlotMode::SelfPlay => (true, 0, 0, 0),
            SlotMode::VsOpponent {
                learner_seat,
                opp_id,
                opp_snap_id,
            } => (false, learner_seat.min((n - 1) as u8), opp_id, opp_snap_id),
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
            opp_snap_id,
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
            is_rgsc_restart: self.is_rgsc_restart,
            rgsc_start_turn: self.rgsc_start_turn,
            t10_appeal: self.t10_appeal[..n].to_vec(),
            t10_cons: self.t10_cons[..n].to_vec(),
            seats,
        });
    }

    fn advance_episode_header(&mut self, opp_snap_ids: &[u32; 256], next_n_players: u8) {
        self.game_seq += 1;
        self.episode_id = self.episode_id.wrapping_add(self.n_envs as u64);
        let np = next_n_players.clamp(2, 4);
        if let Some(nm) = self.next_mode.take() {
            self.mode = match nm {
                SlotMode::SelfPlay => SlotMode::SelfPlay,
                SlotMode::VsOpponent {
                    learner_seat,
                    opp_id,
                    opp_snap_id,
                } => {
                    let sid = if opp_snap_id != 0 {
                        opp_snap_id
                    } else {
                        opp_snap_ids[opp_id as usize]
                    };
                    SlotMode::VsOpponent {
                        learner_seat: learner_seat % np,
                        opp_id,
                        opp_snap_id: sid,
                    }
                }
            };
        } else if let SlotMode::VsOpponent {
            learner_seat,
            opp_id,
            ..
        } = self.mode
        {
            // Rotate seats cleanly across 0..n_players on every reset for exact seat symmetry!
            self.mode = SlotMode::VsOpponent {
                learner_seat: (learner_seat + 1) % np,
                opp_id,
                opp_snap_id: opp_snap_ids[opp_id as usize],
            };
        }
    }

    fn reset_game(&mut self, cfg: &PpoEnvConfig, opp_snap_ids: &[u32; 256], data: &GameData) {
        let next_seq = self.game_seq + 1;
        let preview_mode = self.next_mode.unwrap_or(self.mode);
        let gcfg = Self::build_game_config(self.slot_id, next_seq, preview_mode, cfg);
        self.advance_episode_header(opp_snap_ids, gcfg.n_players);
        self.game_seed = Self::derive_seed(cfg.base_seed, self.slot_id, self.game_seq);
        let gcfg = Self::build_game_config(self.slot_id, self.game_seq, self.mode, cfg);
        let mut state =
            engine::new_game_with_config(self.game_seed, &gcfg, data, cfg.use_py_rng);
        self.history.reset();
        self.knowledge = fresh_knowledge(gcfg.n_players);
        self.sim_block_active = false;
        let actor0 = engine::to_move(&state);
        let tr = if cfg.rgsc_enabled() {
            let (tr, evs) = public_events::capture_public_events_ret(|| {
                advance_forced_tracked_with_history(
                    &mut state,
                    actor0,
                    if cfg.collect_history {
                        Some(&mut self.history)
                    } else {
                        None
                    },
                    data,
                )
            });
            for tk in &mut self.knowledge {
                tk.observe_all(&evs);
            }
            tr
        } else if cfg.collect_history {
            advance_forced_tracked_with_history(&mut state, actor0, Some(&mut self.history), data)
        } else {
            advance_forced_tracked(&mut state, actor0, data)
        };
        self.state = state;
        self.options = tr.options;
        self.game_decisions = 0;
        self.has_open_learner_step = false;
        self.crossed_opp_since_learner = false;
        self.pre_break_money = None;
        self.is_rgsc_restart = false;
        self.rgsc_start_turn = 0;
        self.t10_done = [false; MAX_PLAYERS];
        self.t10_recorded = false;
        self.t10_appeal = [0; MAX_PLAYERS];
        self.t10_cons = [0; MAX_PLAYERS];
        self.rgsc_cur_v_world = None;
        self.rgsc_pending = None;
        self.needs_rgsc_reset = false;
        self.apply_simultaneous_order_flip(cfg, data);
    }

    #[allow(clippy::too_many_arguments)]
    fn install_rgsc_state(
        &mut self,
        cfg: &PpoEnvConfig,
        state: GameState,
        options: Vec<ActionKey>,
        start_turn: u16,
        history: PublicHistoryTracker,
        knowledge: Vec<PublicKnowledgeTracker>,
        data: &GameData,
    ) {
        self.game_seed = Self::derive_seed(cfg.base_seed, self.slot_id, self.game_seq);
        self.state = state;
        self.options = options;
        self.game_decisions = 0;
        self.has_open_learner_step = false;
        self.crossed_opp_since_learner = false;
        self.pre_break_money = None;
        self.history = history;
        self.knowledge = knowledge;
        self.sim_block_active = false;
        self.is_rgsc_restart = true;
        self.rgsc_start_turn = start_turn;
        self.t10_done = [true; MAX_PLAYERS]; // RGSC mid-game continuations excluded from Turn-0 T10 health!
        self.t10_recorded = true;
        self.t10_appeal = [0; MAX_PLAYERS];
        self.t10_cons = [0; MAX_PLAYERS];
        self.rgsc_cur_v_world = None;
        self.rgsc_pending = None;
        self.needs_rgsc_reset = false;
        self.apply_simultaneous_order_flip(cfg, data);
    }

    fn step_one(
        &mut self,
        action_idx: usize,
        cfg: &PpoEnvConfig,
        opp_snap_ids: &[u32; 256],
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
        let collect_hist = cfg.collect_history;
        let pre_pub_history = if collect_hist && was_policy == 0 {
            let mut h = [0.0f32; PUB_HISTORY_DIM];
            self.history.encode_for_actor(actor, &self.state, &mut h);
            Some(h)
        } else {
            None
        };
        let step_turn_act = if collect_hist {
            classify_turn_action(&self.state, &chosen)
        } else {
            -1i8
        };
        let pre_hist_snap = if collect_hist {
            Some(PublicPreSnap::capture(&self.state, actor))
        } else {
            None
        };
        let rgsc_on = cfg.rgsc_enabled();
        let pre_rgsc_snap = if rgsc_on && was_policy == 0 {
            if let Some((v_ep, v_actor, v_prev)) = self.rgsc_cur_v_world.take() {
                let actor_turn = self.state.players[actor as usize].turns_taken;
                if v_ep == ep_id
                    && v_actor == actor
                    && actor_turn >= cfg.rgsc_min_turn
                    && actor_turn <= cfg.rgsc_max_turn
                    && is_rgsc_candidate_step(&self.state, &chosen)
                {
                    Some((
                        v_prev,
                        actor_turn,
                        self.state.clone(),
                        self.history.clone(),
                        self.knowledge.clone(),
                        self.state.deck.len(),
                        self.state.final_deck.len(),
                        self.state.display,
                        self.state.rng.clone(),
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            self.rgsc_cur_v_world = None;
            None
        };

        let (tr, break_occ, break_inc) = if cfg.collect_inc_aux || rgsc_on {
            let (tr, evs) = public_events::capture_public_events_ret(|| {
                engine::step_trusted(&mut self.state, &chosen, data);
                if let Some(ref snap) = pre_hist_snap {
                    self.history
                        .record_public_action_snap(actor, snap, &chosen, &self.state, data);
                    advance_forced_tracked_with_history(
                        &mut self.state,
                        actor,
                        Some(&mut self.history),
                        data,
                    )
                } else {
                    advance_forced_tracked(&mut self.state, actor, data)
                }
            });
            if rgsc_on {
                for tk in &mut self.knowledge {
                    tk.observe_all(&evs);
                }
            }
            let mut occ = 0u8;
            let mut inc = [0.0f32; 2];
            if cfg.collect_inc_aux {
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
            }
            (tr, occ, inc)
        } else {
            engine::step_trusted(&mut self.state, &chosen, data);
            let tr = if let Some(ref snap) = pre_hist_snap {
                self.history
                    .record_public_action_snap(actor, snap, &chosen, &self.state, data);
                advance_forced_tracked_with_history(
                    &mut self.state,
                    actor,
                    Some(&mut self.history),
                    data,
                )
            } else {
                advance_forced_tracked(&mut self.state, actor, data)
            };
            (tr, 0u8, [0.0f32; 2])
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

        let n_p = self.state.n_players();
        let n_p_u8 = n_p as u8;

        // Independent Turn-0 opening health capture across all active seats 0..n_p
        if !self.is_rgsc_restart {
            let mut all_done = true;
            for s in 0..n_p {
                if !self.t10_done[s] && self.state.players[s].turns_taken >= 10 {
                    self.t10_done[s] = true;
                    self.t10_appeal[s] = self.state.players[s].appeal as i16;
                    self.t10_cons[s] = self.state.players[s].conservation as i16;
                }
                if !self.t10_done[s] {
                    all_done = false;
                }
            }
            if !self.t10_recorded && all_done {
                self.t10_recorded = true;
                self.turn0_t10_games += 1;
                self.turn0_t10_seats += n_p as u64;
                for s in 0..n_p {
                    self.turn0_t10_appeal_sum += self.t10_appeal[s] as i64;
                    self.turn0_t10_cons_sum += self.t10_cons[s] as i64;
                }
            }
        }

        let eff_max_decisions = (max_decisions.saturating_mul(n_p_u8 as u32)) / 2;
        let is_over = self.state.over;
        let is_trunc =
            !is_over && (tr.options.is_empty() || self.game_decisions >= eff_max_decisions);

        if is_over || is_trunc {
            self.rgsc_pending = None;
            self.rgsc_cur_v_world = None;
        } else if rgsc_on {
            if was_policy == 0 {
                if let Some((
                    v_prev,
                    pre_turn,
                    pre_state,
                    pre_history,
                    pre_knowledge,
                    pre_deck_len,
                    pre_fdeck_len,
                    pre_display,
                    pre_rng,
                )) = pre_rgsc_snap
                {
                    if is_deterministic_transition(
                        pre_deck_len,
                        pre_fdeck_len,
                        &pre_display,
                        &pre_rng,
                        &self.state,
                    ) {
                        self.rgsc_pending = Some(RgscPending {
                            episode_id: ep_id,
                            actor,
                            v_prev,
                            turn: pre_turn,
                            pre_state,
                            pre_history,
                            pre_knowledge,
                        });
                    } else {
                        self.rgsc_det_skipped_rng += 1;
                        self.rgsc_pending = None;
                    }
                } else {
                    self.rgsc_pending = None;
                }
            } else {
                self.rgsc_pending = None;
            }
        }

        let opp_pri = opp_primary_idx(&self.state, actor as usize).min(MAX_PLAYERS - 1);

        if was_policy == 0 {
            let forced_opp_turn = if collect_hist {
                tr.forced_turn_by_seat[opp_pri]
            } else {
                -1
            };
            if is_over {
                let (sc, tb, n) = state_scores_and_tiebreaks(&self.state);
                let (outcome_all, vp_margin_all, _) =
                    hybrid_rank_outcomes_and_margins(&sc[..n], &tb[..n]);
                let outcome = outcome_all[actor as usize];
                let margin = vp_margin_all[actor as usize];
                let faux = extract_final_aux(&self.state);
                self.total_games += 1;
                self.push_audit(false, data);
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                    pub_history: pre_pub_history,
                    turn_action: step_turn_act,
                    forced_opp_turn,
                }))
            } else if is_trunc {
                self.total_games += 1;
                self.truncated_games += 1;
                self.push_audit(true, data);
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                    pub_history: pre_pub_history,
                    turn_action: step_turn_act,
                    forced_opp_turn,
                }))
            } else {
                self.options = tr.options;
                self.crossed_opp_since_learner = tr.crossed_opp_turn;
                self.apply_simultaneous_order_flip(cfg, data);
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                    pub_history: pre_pub_history,
                    turn_action: step_turn_act,
                    forced_opp_turn,
                }))
            }
        } else {
            // Opponent acted in a VsOpponent slot
            let learner_seat = match self.mode {
                SlotMode::VsOpponent { learner_seat, .. } => learner_seat.min(n_p_u8 - 1),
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
            let opp_turn = if collect_hist && self.has_open_learner_step {
                let eff_act = if step_turn_act != -1 {
                    step_turn_act
                } else {
                    tr.forced_turn_by_seat[(actor as usize).min(MAX_PLAYERS - 1)]
                };
                if eff_act != -1 {
                    Some(OppTurnEvent {
                        slot_id: self.slot_id as i32,
                        episode_id: ep_id,
                        actor,
                        action_kind: eff_act,
                    })
                } else {
                    None
                }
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
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                SlotStepOutcome::Opp {
                    delayed: dt,
                    opp_break,
                    opp_turn,
                }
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
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                SlotStepOutcome::Opp {
                    delayed: dt,
                    opp_break,
                    opp_turn,
                }
            } else {
                self.options = tr.options;
                self.apply_simultaneous_order_flip(cfg, data);
                SlotStepOutcome::Opp {
                    delayed: None,
                    opp_break,
                    opp_turn,
                }
            }
        }
    }
}

fn compute_pool_modes(n_envs: usize, pool_fraction: f32, opp_snap_id: u32) -> Vec<SlotMode> {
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
                opp_snap_id,
            });
        }
    }
    modes
}

/// Deterministically assign slots to multiple `opp_id >= 1` groups (remainder = `SelfPlay`).
fn compute_group_modes(
    n_envs: usize,
    groups: &[(u8, f32)],
    opp_snap_ids: &[u32; 256],
    immediate: bool,
) -> Result<Vec<SlotMode>, PpoError> {
    let mut counts: Vec<(u8, usize)> = Vec::with_capacity(groups.len());
    let mut total_opp: usize = 0;
    for &(oid, frac) in groups {
        if oid == 0 {
            return Err(PpoError::InvalidState(
                "group opp_id must be >= 1 (0 is reserved for learner)".to_string(),
            ));
        }
        let f = frac.clamp(0.0, 1.0);
        if f <= 0.0 {
            continue;
        }
        let mut n_g = ((n_envs as f32) * f).round() as usize;
        if n_g == 0 && f > 0.0 {
            n_g = 1;
        }
        if total_opp + n_g > n_envs {
            n_g = n_envs.saturating_sub(total_opp);
        }
        if n_g > 0 {
            counts.push((oid, n_g));
            total_opp += n_g;
        }
    }
    let n_sp = n_envs.saturating_sub(total_opp);
    let mut modes = Vec::with_capacity(n_envs);
    for _ in 0..n_sp {
        modes.push(SlotMode::SelfPlay);
    }
    for (oid, n_g) in counts {
        let sid = if immediate {
            opp_snap_ids[oid as usize]
        } else {
            0
        };
        for j in 0..n_g {
            modes.push(SlotMode::VsOpponent {
                learner_seat: (j % 2) as u8,
                opp_id: oid,
                opp_snap_id: sid,
            });
        }
    }
    Ok(modes)
}

/// Compute contiguous `opp_id` slice boundaries and rewrite `opp_opt_buf.owner`
/// in-place to group-local 0-based indices `[0..(n_end - n_start))` for every group.
fn finalize_opp_groups(
    slots: &[PpoSlot],
    opp_slot_indices: &[usize],
    opp_opt_buf: &mut PackedOptionBuffers<'_>,
) -> Vec<OppGroupSlice> {
    let n_o = opp_slot_indices.len();
    if n_o == 0 {
        return Vec::new();
    }
    let mut groups: Vec<OppGroupSlice> = Vec::new();
    let mut m_cursor = 0usize;
    let mut g_start_n = 0usize;
    let mut g_start_m = 0usize;
    let mut cur_id = slots[opp_slot_indices[0]].active_policy();

    for (i, &si) in opp_slot_indices.iter().enumerate() {
        let pid = slots[si].active_policy();
        if pid != cur_id {
            if g_start_n > 0 {
                let shift = g_start_n as i32;
                for o in &mut opp_opt_buf.owner[g_start_m..m_cursor] {
                    *o -= shift;
                }
            }
            groups.push(OppGroupSlice {
                opp_id: cur_id,
                n_start: g_start_n,
                n_end: i,
                m_start: g_start_m,
                m_end: m_cursor,
            });
            cur_id = pid;
            g_start_n = i;
            g_start_m = m_cursor;
        }
        m_cursor += opp_opt_buf.counts[i] as usize;
    }
    if g_start_n > 0 {
        let shift = g_start_n as i32;
        for o in &mut opp_opt_buf.owner[g_start_m..m_cursor] {
            *o -= shift;
        }
    }
    groups.push(OppGroupSlice {
        opp_id: cur_id,
        n_start: g_start_n,
        n_end: n_o,
        m_start: g_start_m,
        m_end: m_cursor,
    });
    groups
}

/// Resolve deferred resets on completed/truncated slots when `Turn-stratified TTL=1 RGSC` is enabled.
fn finish_rgsc_resets(
    slots: &mut [PpoSlot],
    cfg: &PpoEnvConfig,
    opp_snap_ids: &[u32; 256],
    rgsc_buf: &mut RgscBuffer,
    rgsc_rng: &mut GameRng,
    data: &GameData,
) {
    for slot in slots.iter_mut() {
        if !slot.needs_rgsc_reset {
            continue;
        }
        slot.needs_rgsc_reset = false;
        let can_rgsc = !cfg.rgsc_selfplay_only || slot.next_episode_is_selfplay();
        let popped = if can_rgsc
            && !rgsc_buf.is_empty()
            && rng_uniform_f32(rgsc_rng) < cfg.rgsc_restart_prob
        {
            rgsc_buf.pop_prioritized(rgsc_rng)
        } else {
            None
        };
        if let Some(entry) = popped {
            let actor = engine::to_move(&entry.state);
            let mut entry_knowledge = entry.knowledge;
            let mut det_state = determinize::constrained_determinize_v2(
                &entry.state,
                actor,
                &entry_knowledge[actor as usize],
                rgsc_rng,
                data,
            );
            det_state.hidden_reveal_epoch = entry.state.hidden_reveal_epoch;
            for (s, tk) in entry_knowledge.iter_mut().enumerate() {
                if s != actor as usize {
                    tk.self_discarded_final_bottom.clear();
                    tk.self_discarded_final_pile.clear();
                }
            }
            let mut entry_hist = entry.history;
            let (tr, evs) = public_events::capture_public_events_ret(|| {
                advance_forced_tracked_with_history(
                    &mut det_state,
                    actor,
                    if cfg.collect_history {
                        Some(&mut entry_hist)
                    } else {
                        None
                    },
                    data,
                )
            });
            for tk in &mut entry_knowledge {
                tk.observe_all(&evs);
            }
            if !det_state.over && !tr.options.is_empty() {
                let np = det_state.n_players() as u8;
                slot.advance_episode_header(opp_snap_ids, np);
                slot.install_rgsc_state(
                    cfg,
                    det_state,
                    tr.options,
                    entry.turn,
                    entry_hist,
                    entry_knowledge,
                    data,
                );
                slot.rgsc_restarts += 1;
                slot.rgsc_restart_turn_sum += entry.turn as u64;
                continue;
            }
        }
        slot.reset_game(cfg, opp_snap_ids, data);
        slot.turn0_resets += 1;
    }
}

/// Encode sorted opponent slots (`cur_opp_slots`, sorted by `(opp_id, slot_id)`) into strictly
/// isolated per-generation batches (`encoder_version ∈ {18, 21}`, ALWAYS `privileged = false`).
fn encode_opp_groups_isolated(
    slots: &[PpoSlot],
    cur_opp_slots: &[usize],
    opp_encoder_versions: &[u8; 256],
    max_seats: usize,
    pack_len: Option<usize>,
    data: &GameData,
) -> Vec<OppEncodedGroup> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < cur_opp_slots.len() {
        let oid = slots[cur_opp_slots[idx]].active_policy();
        let start = idx;
        while idx < cur_opp_slots.len() && slots[cur_opp_slots[idx]].active_policy() == oid {
            idx += 1;
        }
        let group_slots = &cur_opp_slots[start..idx];
        let slot_indices: Vec<i32> = group_slots.iter().map(|&si| si as i32).collect();
        let ver = opp_encoder_versions[oid as usize];
        let (n_states, n_options, eff_ver, batch) = match ver {
            21 => {
                let items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> =
                    group_slots
                        .iter()
                        .map(|&si| {
                            let s = &slots[si];
                            (&s.state, Some(&s.history), s.options.as_slice())
                        })
                        .collect();
                let b21 = encode_batch_v21_slabs(&items, false, pack_len, data);
                let n_st = b21.batch_size;
                let n_op = b21.total_options;
                (n_st, n_op, 21u8, OppGroupBatch::V21(b21))
            }
            _ => {
                // Generation 18 (Arkos 1.9 Universal 600M `max_seats=4` or 2P `max_seats=2`, strictly `privileged = false`).
                let enc_cfg = EncodeConfig {
                    max_seats,
                    privileged: false,
                    compact_option_cells: true,
                    omit_option_effects: true,
                    v18_housing: true,
                    euclid_rel_seat: false,
                };
                let items: Vec<(&GameState, &[ActionKey])> = group_slots
                    .iter()
                    .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                    .collect();
                let bv18 = encode_batch(&items, enc_cfg, data);
                let n_st = bv18.batch_size;
                let n_op = bv18.total_options;
                (n_st, n_op, 18u8, OppGroupBatch::V18(bv18))
            }
        };
        out.push(OppEncodedGroup {
            opp_id: oid,
            encoder_version: eff_ver,
            slot_indices,
            n_states,
            n_options,
            batch,
        });
    }
    out
}

/// Multi-core zero-copy vectorized PPO environment with fused single-barrier `step + encode`.
pub struct PpoVecEnv {
    cfg: PpoEnvConfig,
    pool: rayon::ThreadPool,
    slots: Vec<PpoSlot>,
    cur_learner_slots: Vec<usize>,
    /// Sorted by `(active_policy(), slot_id)` so each `opp_id` occupies a contiguous slice.
    cur_opp_slots: Vec<usize>,
    /// Per-`opp_id` current snapshot generation stamped onto newly reset `VsOpponent` episodes.
    opp_snap_ids: [u32; 256],
    /// Per-`opp_id` encoder generation (`18` or `21`) for multi-generation opponent isolation.
    opp_encoder_versions: [u8; 256],
    /// Saved `StepMeta` if `step_and_encode_*` stepped envs then hit `BufferTooSmall`.
    pending_overflow_meta: Option<StepMeta>,
    /// `Turn-stratified TTL=1 RGSC` Prioritized Regret Buffer (`TTL = 1`, bounded capacity).
    rgsc_buf: RgscBuffer,
    /// Deterministic RNG solely for PRB eviction/sampling, restart coin flips, and re-determinization.
    rgsc_rng: GameRng,
}

impl PpoVecEnv {
    pub fn new(mut cfg: PpoEnvConfig, data: &GameData) -> Self {
        assert!(cfg.n_envs > 0, "n_envs must be > 0");
        if cfg.enc_v21 {
            // `enc_v21u` natively embeds `pub_history_v2` (130d), so history tracking MUST be live!
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.num_threads.max(1))
            .build()
            .expect("failed to build PpoVecEnv rayon threadpool");
        let opp_snap_ids = [0u32; 256];
        let default_opp_ver: u8 = if cfg.enc_v21 { 21 } else { 18 };
        let opp_encoder_versions = [default_opp_ver; 256];
        let modes = compute_pool_modes(cfg.n_envs, cfg.pool_fraction, 0);
        let slots: Vec<PpoSlot> = pool.install(|| {
            (0..cfg.n_envs)
                .into_par_iter()
                .map(|sid| PpoSlot::new(sid, cfg.n_envs, modes[sid], &cfg, data))
                .collect()
        });
        let n_envs = cfg.n_envs;
        let rgsc_buf =
            RgscBuffer::new_stratified(cfg.rgsc_max_buf, cfg.rgsc_min_turn, cfg.rgsc_max_turn);
        let rgsc_rng = GameRng::fast(cfg.base_seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut env = Self {
            cfg,
            pool,
            slots,
            cur_learner_slots: Vec::with_capacity(n_envs),
            cur_opp_slots: Vec::with_capacity(n_envs),
            opp_snap_ids,
            opp_encoder_versions,
            pending_overflow_meta: None,
            rgsc_buf,
            rgsc_rng,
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

    pub fn set_asym_selfplay_prob(&mut self, prob: f32) {
        self.cfg.asym_selfplay_prob = prob.clamp(0.0, 1.0);
    }

    pub fn set_asym_excluded_maps(&mut self, maps: Vec<MapId>) {
        self.cfg.asym_excluded_maps = maps;
    }

    pub fn set_opp_snap_id(&mut self, opp_id: u8, snap_id: u32) {
        self.opp_snap_ids[opp_id as usize] = snap_id;
    }

    /// Assign an explicit encoder generation (`18` or `21`) to opponent group `opp_id >= 1`.
    pub fn set_opp_encoder_version(&mut self, opp_id: u8, ver: u8) -> Result<(), PpoError> {
        if opp_id == 0 {
            return Err(PpoError::InvalidAction(
                "opp_id must be >= 1 (0 is reserved for learner)".to_string(),
            ));
        }
        if !matches!(ver, 18 | 21) {
            return Err(PpoError::InvalidAction(format!(
                "unsupported opp encoder_version {ver}: expected one of {{18, 21}}"
            )));
        }
        self.opp_encoder_versions[opp_id as usize] = ver;
        Ok(())
    }

    #[inline]
    pub fn opp_encoder_version(&self, opp_id: u8) -> u8 {
        self.opp_encoder_versions[opp_id as usize]
    }

    pub fn num_learner_slots(&self) -> usize {
        self.cur_learner_slots.len()
    }

    pub fn num_opp_slots(&self) -> usize {
        self.cur_opp_slots.len()
    }

    pub fn has_vs_opponent_slots(&self) -> bool {
        self.slots.iter().any(|s| {
            !matches!(s.mode, SlotMode::SelfPlay)
                || matches!(s.next_mode, Some(SlotMode::VsOpponent { .. }))
        })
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
        self.cur_opp_slots
            .sort_unstable_by_key(|&si| (self.slots[si].active_policy(), si));
    }

    pub fn set_pool_fraction(&mut self, pool_fraction: f32, immediate: bool) {
        self.cfg.pool_fraction = pool_fraction.clamp(0.0, 1.0);
        let sid = if immediate { self.opp_snap_ids[1] } else { 0 };
        let modes = compute_pool_modes(self.cfg.n_envs, self.cfg.pool_fraction, sid);
        self.set_slot_modes(&modes, immediate)
            .expect("internal modes len mismatch");
    }

    pub fn set_group_fractions(
        &mut self,
        groups: &[(u8, f32)],
        immediate: bool,
    ) -> Result<(), PpoError> {
        let modes = compute_group_modes(self.cfg.n_envs, groups, &self.opp_snap_ids, immediate)?;
        let total_opp: f32 = groups
            .iter()
            .map(|&(_, f)| f.clamp(0.0, 1.0))
            .sum::<f32>()
            .clamp(0.0, 1.0);
        self.cfg.pool_fraction = total_opp;
        self.set_slot_modes(&modes, immediate)
    }

    pub fn set_slot_modes(&mut self, modes: &[SlotMode], immediate: bool) -> Result<(), PpoError> {
        if modes.len() != self.slots.len() {
            return Err(PpoError::InvalidState(format!(
                "modes len {} != n_envs {}",
                modes.len(),
                self.slots.len()
            )));
        }
        for (slot, &m_in) in self.slots.iter_mut().zip(modes.iter()) {
            let np = slot.state.n_players() as u8;
            let m = match m_in {
                SlotMode::VsOpponent {
                    learner_seat,
                    opp_id,
                    opp_snap_id,
                } => SlotMode::VsOpponent {
                    learner_seat: if immediate {
                        learner_seat % np
                    } else {
                        learner_seat
                    },
                    opp_id,
                    opp_snap_id: if immediate && opp_snap_id == 0 {
                        self.opp_snap_ids[opp_id as usize]
                    } else {
                        opp_snap_id
                    },
                },
                SlotMode::SelfPlay => SlotMode::SelfPlay,
            };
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

    pub fn reset_slots(&mut self, slot_indices: &[usize], data: &GameData) -> Result<(), PpoError> {
        let n = self.slots.len();
        for &si in slot_indices {
            if si >= n {
                return Err(PpoError::InvalidState(format!(
                    "reset_slots index {si} out of range [0, {n})"
                )));
            }
        }
        let cfg = &self.cfg;
        let snap_ids = &self.opp_snap_ids;
        if slot_indices.len() >= 32 {
            let mut mask = vec![false; n];
            for &si in slot_indices {
                mask[si] = true;
            }
            self.pool.install(|| {
                self.slots
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, slot)| {
                        if mask[i] {
                            slot.reset_game(cfg, snap_ids, data);
                        }
                    });
            });
        } else {
            for &si in slot_indices {
                self.slots[si].reset_game(cfg, snap_ids, data);
            }
        }
        self.pending_overflow_meta = None;
        self.refresh_partitions();
        Ok(())
    }

    pub fn reset_stats(&mut self) {
        for s in &mut self.slots {
            s.total_decisions = 0;
            s.total_learner_decisions = 0;
            s.total_opp_decisions = 0;
            s.total_games = 0;
            s.truncated_games = 0;
            s.rgsc_det_skipped_rng = 0;
            s.rgsc_restarts = 0;
            s.turn0_resets = 0;
            s.rgsc_restart_turn_sum = 0;
            s.turn0_t10_games = 0;
            s.turn0_t10_seats = 0;
            s.turn0_t10_appeal_sum = 0;
            s.turn0_t10_cons_sum = 0;
            s.audits.clear();
        }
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

    // ------------------------------------------------------------------------
    // Legacy Zero-Copy Packed v18 Rollout API (100% Backward Compatible)
    // ------------------------------------------------------------------------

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

        let (l_res, o_res, opp_groups) = self.pool.install(|| -> Result<_, PpoError> {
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

            let (or, og) = if let Some((osb, oob)) = opp_bufs {
                let o_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_opp_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let res = encode_batch_packed_into(&o_items, o_cfg, data, osb, Some(oob))
                    .map_err(PpoError::BufferTooSmall)?;
                let groups = finalize_opp_groups(&self.slots, &self.cur_opp_slots, oob);
                (res, groups)
            } else {
                (
                    arknova_encode::PackedEncodeResult {
                        batch_size: 0,
                        total_options: 0,
                        pack_len: 1,
                    },
                    Vec::new(),
                )
            };
            Ok((lr, or, og))
        })?;

        Ok(self.build_initial_meta(
            l_res.batch_size,
            l_res.total_options,
            l_res.pack_len,
            o_res.batch_size,
            o_res.total_options,
            o_res.pack_len,
            opp_groups,
            true,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_initial_meta(
        &self,
        n_l_enc: usize,
        m_l: usize,
        pack_l: usize,
        n_o: usize,
        m_o: usize,
        pack_o: usize,
        opp_groups: Vec<OppGroupSlice>,
        include_opp_hist: bool,
    ) -> InitialEncodeMeta {
        let n_l = self.cur_learner_slots.len();
        let mut learner_slots = Vec::with_capacity(n_l);
        let mut actor = Vec::with_capacity(n_l);
        let mut n_players = Vec::with_capacity(n_l);
        let mut is_turn = Vec::with_capacity(n_l);
        let mut crossed_opp_turn = Vec::with_capacity(n_l);
        let mut episode_id = Vec::with_capacity(n_l);
        let mut turn_number = Vec::with_capacity(n_l);
        let mut is_rgsc_restart = Vec::with_capacity(n_l);
        let mut pub_history = if self.cfg.collect_history {
            Some(Vec::with_capacity(n_l * PUB_HISTORY_DIM))
        } else {
            None
        };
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
            is_rgsc_restart.push(u8::from(s.is_rgsc_restart));
            if let Some(ref mut ph) = pub_history {
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                s.history
                    .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                ph.extend_from_slice(&row);
            }
            if let Some(ref mut bcs) = boot_cur_stats {
                bcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut bip) = boot_in_break_phase2 {
                bip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let opp_pub_history = if include_opp_hist && self.cfg.collect_history {
            let mut oph = Vec::with_capacity(self.cur_opp_slots.len() * PUB_HISTORY_DIM);
            for &si in &self.cur_opp_slots {
                let s = &self.slots[si];
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                s.history
                    .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                oph.extend_from_slice(&row);
            }
            Some(oph)
        } else {
            None
        };
        let opp_slots: Vec<i32> = self.cur_opp_slots.iter().map(|&si| si as i32).collect();
        InitialEncodeMeta {
            n_l: n_l_enc,
            m_l,
            pack_l,
            n_o,
            m_o,
            pack_o,
            learner_slots,
            opp_slots,
            opp_groups,
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            is_rgsc_restart,
            pub_history,
            opp_pub_history,
            boot_cur_stats,
            boot_in_break_phase2,
        }
    }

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
        Ok(self.build_bootstrap_meta(res.batch_size, res.pack_len))
    }

    fn build_bootstrap_meta(&self, batch_size: usize, pack_len: usize) -> BootstrapMeta {
        let n = self.slots.len();
        let mut actor = Vec::with_capacity(n);
        let mut n_players = Vec::with_capacity(n);
        let mut is_turn = Vec::with_capacity(n);
        let mut crossed_opp_turn = Vec::with_capacity(n);
        let mut episode_id = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);
        let mut pub_history = if self.cfg.collect_history {
            Some(Vec::with_capacity(n * PUB_HISTORY_DIM))
        } else {
            None
        };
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
            if let Some(ref mut ph) = pub_history {
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                s.history
                    .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                ph.extend_from_slice(&row);
            }
            if let Some(ref mut bcs) = boot_cur_stats {
                bcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut bip) = boot_in_break_phase2 {
                bip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        BootstrapMeta {
            n_envs: batch_size,
            pack_len,
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            pub_history,
            boot_cur_stats,
            boot_in_break_phase2,
        }
    }

    pub fn encode_multiseat_bootstrap_into(
        &self,
        state_buf: &mut PackedStateBuffers<'_>,
        data: &GameData,
    ) -> Result<MultiSeatBootstrapMeta, PpoError> {
        let cfg = self.learner_enc_cfg();
        let (row_slots, row_seats, actor, n_players, is_turn, crossed_opp_turn, episode_id, turn_number) =
            self.collect_multiseat_rows();
        let items: Vec<(&GameState, usize)> = row_slots
            .iter()
            .zip(row_seats.iter())
            .map(|(&si, &seat)| (&self.slots[si as usize].state, seat as usize))
            .collect();
        let res = self.pool.install(|| {
            encode_batch_packed_as_seats_into(&items, cfg, data, state_buf)
                .map_err(PpoError::BufferTooSmall)
        })?;
        Ok(MultiSeatBootstrapMeta {
            n_rows: res.batch_size,
            pack_len: res.pack_len,
            row_slots,
            row_seats,
            n_envs: self.slots.len(),
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
        })
    }

    #[allow(clippy::type_complexity)]
    fn collect_multiseat_rows(
        &self,
    ) -> (
        Vec<i32>,
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
        Vec<u64>,
        Vec<i16>,
    ) {
        let n = self.slots.len();
        let mut row_slots = Vec::with_capacity(n * 3);
        let mut row_seats = Vec::with_capacity(n * 3);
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
                    }
                }
                SlotMode::VsOpponent { learner_seat, .. } => {
                    let ls = (learner_seat as usize).min(np - 1);
                    row_slots.push(si as i32);
                    row_seats.push(ls as u8);
                }
            }
        }
        (
            row_slots,
            row_seats,
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
        )
    }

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
        for (i, &a) in actions.iter().enumerate() {
            let n_opts = self.slots[i].options.len();
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "slot {i}: action_idx {a} out of range [0, {n_opts})"
                )));
            }
        }

        let cfg = &self.cfg;
        let snap_ids = &self.opp_snap_ids;
        let l_cfg = self.learner_enc_cfg();
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(actions[i] as usize, cfg, snap_ids, data))
                .collect();

            if cfg.rgsc_enabled() {
                finish_rgsc_resets(slots, cfg, snap_ids, rgsc_buf, rgsc_rng, data);
            }

            let any_opp = slots.iter().any(|s| s.active_policy() != 0);
            if any_opp {
                return (outcomes, None);
            }

            let items: Vec<(&GameState, &[ActionKey])> = slots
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
        let mut meta = self.assemble_step_meta(outcomes, true);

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
                let og = finalize_opp_groups(&self.slots, &self.cur_opp_slots, opp_opt_buf);
                Ok::<_, String>((lr, or, og))
            });
            return match dual_res {
                Ok((lr, or, og)) => {
                    let mut meta = self.pending_overflow_meta.take().unwrap();
                    meta.n_l = lr.batch_size;
                    meta.m_l = lr.total_options;
                    meta.pack_l = lr.pack_len;
                    meta.n_o = or.batch_size;
                    meta.m_o = or.total_options;
                    meta.pack_o = or.pack_len;
                    meta.opp_groups = og;
                    Ok(meta)
                }
                Err(msg) => Err(PpoError::BufferTooSmall(msg)),
            };
        }

        let slot_actions = self.validate_dual_actions(learner_actions, opp_actions)?;

        let cfg = &self.cfg;
        let snap_ids = &self.opp_snap_ids;
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, new_l_slots, new_o_slots, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(slot_actions[i], cfg, snap_ids, data))
                .collect();

            if cfg.rgsc_enabled() {
                finish_rgsc_resets(slots, cfg, snap_ids, rgsc_buf, rgsc_rng, data);
            }

            let mut new_l = Vec::with_capacity(slots.len());
            let mut new_o = Vec::with_capacity(slots.len());
            for (i, slot) in slots.iter().enumerate() {
                if slot.active_policy() == 0 {
                    new_l.push(i);
                } else {
                    new_o.push(i);
                }
            }
            new_o.sort_unstable_by_key(|&si| (slots[si].active_policy(), si));

            let l_items: Vec<(&GameState, &[ActionKey])> = new_l
                .iter()
                .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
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
                        .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                        .collect();
                    encode_batch_packed_into(&o_items, o_cfg, data, opp_state_buf, Some(opp_opt_buf))
                        .map(|or| {
                            let og = finalize_opp_groups(slots, &new_o, opp_opt_buf);
                            (lr, or, og)
                        })
                }
                Err(e) => Err(e),
            };
            (outcomes, new_l, new_o, dual_res)
        });

        self.cur_learner_slots = new_l_slots;
        self.cur_opp_slots = new_o_slots;
        let mut meta = self.assemble_step_meta(outcomes, true);

        match enc_res {
            Ok((lr, or, og)) => {
                meta.n_l = lr.batch_size;
                meta.m_l = lr.total_options;
                meta.pack_l = lr.pack_len;
                meta.n_o = or.batch_size;
                meta.m_o = or.total_options;
                meta.pack_o = or.pack_len;
                meta.opp_groups = og;
                Ok(meta)
            }
            Err(msg) => {
                self.pending_overflow_meta = Some(meta);
                Err(PpoError::BufferTooSmall(msg))
            }
        }
    }

    fn validate_dual_actions(
        &self,
        learner_actions: &[i32],
        opp_actions: &[i32],
    ) -> Result<Vec<usize>, PpoError> {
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
        Ok(slot_actions)
    }

    fn assemble_step_meta(&self, outcomes: Vec<SlotStepOutcome>, include_opp_hist: bool) -> StepMeta {
        let collect_inc = self.cfg.collect_inc_aux;
        let collect_hist = self.cfg.collect_history;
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
        let mut step_pub_history = if collect_hist {
            Some(Vec::with_capacity(cap_l * PUB_HISTORY_DIM))
        } else {
            None
        };
        let mut step_turn_action = if collect_hist {
            Some(Vec::with_capacity(cap_l))
        } else {
            None
        };
        let mut step_forced_opp_turn = if collect_hist {
            Some(Vec::with_capacity(cap_l))
        } else {
            None
        };
        let mut opp_turn_events = Vec::new();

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
                    if let Some(ref mut sph) = step_pub_history {
                        if let Some(ref h) = ls.pub_history {
                            sph.extend_from_slice(h);
                        } else {
                            sph.extend_from_slice(&[0.0f32; PUB_HISTORY_DIM]);
                        }
                    }
                    if let Some(ref mut sta) = step_turn_action {
                        sta.push(ls.turn_action);
                    }
                    if let Some(ref mut sfot) = step_forced_opp_turn {
                        sfot.push(ls.forced_opp_turn);
                    }
                }
                SlotStepOutcome::Opp {
                    delayed,
                    opp_break,
                    opp_turn,
                } => {
                    if let Some(dt) = delayed {
                        delayed_terminals.push(dt);
                    }
                    if let Some(ob) = opp_break {
                        opp_break_events.push(ob);
                    }
                    if let Some(ot) = opp_turn {
                        opp_turn_events.push(ot);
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
        let mut next_is_rgsc_restart = Vec::with_capacity(n_l);
        let mut next_pub_history = if collect_hist {
            Some(Vec::with_capacity(n_l * PUB_HISTORY_DIM))
        } else {
            None
        };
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
            next_is_rgsc_restart.push(u8::from(s.is_rgsc_restart));
            if let Some(ref mut nph) = next_pub_history {
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                s.history
                    .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                nph.extend_from_slice(&row);
            }
            if let Some(ref mut nbcs) = next_boot_cur_stats {
                nbcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut nbip) = next_boot_in_break_phase2 {
                nbip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let next_opp_pub_history = if include_opp_hist && collect_hist {
            let mut oph = Vec::with_capacity(self.cur_opp_slots.len() * PUB_HISTORY_DIM);
            for &si in &self.cur_opp_slots {
                let s = &self.slots[si];
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                s.history
                    .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                oph.extend_from_slice(&row);
            }
            Some(oph)
        } else {
            None
        };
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
            step_pub_history,
            step_turn_action,
            step_forced_opp_turn,
            opp_turn_events,
            n_l,
            m_l: 0,
            pack_l: 1,
            n_o: opp_slots.len(),
            m_o: 0,
            pack_o: 1,
            learner_slots,
            opp_slots,
            opp_groups: Vec::new(),
            next_actor,
            next_n_players,
            next_is_turn,
            next_crossed_opp_turn,
            next_episode_id,
            next_turn_number,
            next_is_rgsc_restart,
            next_pub_history,
            next_opp_pub_history,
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

    /// Record learner scalar `V_world` predictions (actor perspective, length `n_l`) for the
    /// current tick BEFORE calling `step_and_encode_*`.
    /// On 2P (`n_players == 2`), flips sign when actor flips (`-v_now`); on 3P/4P (`n_players >= 3`),
    /// only resolves same-actor transitions (never applies invalid 2P zero-sum negation).
    pub fn record_v_world(&mut self, v_world: &[f32]) -> Result<usize, PpoError> {
        if v_world.len() != self.cur_learner_slots.len() {
            return Err(PpoError::InvalidAction(format!(
                "v_world len {} != cur_learner_slots {}",
                v_world.len(),
                self.cur_learner_slots.len()
            )));
        }
        if self.cfg.rgsc_restart_prob <= 0.0 {
            return Ok(0);
        }
        let mut pushed_now = 0usize;
        for (&si, &v_now) in self.cur_learner_slots.iter().zip(v_world.iter()) {
            let slot = &mut self.slots[si];
            let actor_now = engine::to_move(&slot.state);
            let n_p = slot.state.n_players();
            if let Some(pending) = slot.rgsc_pending.take() {
                if pending.episode_id == slot.episode_id
                    && v_now.is_finite()
                    && pending.v_prev.is_finite()
                    && (actor_now == pending.actor || n_p == 2)
                {
                    let v_aligned = if actor_now == pending.actor {
                        v_now
                    } else {
                        -v_now
                    };
                    let diff = v_aligned - pending.v_prev;
                    let td_drop = diff * diff;
                    if self.rgsc_buf.push(
                        td_drop,
                        pending.turn,
                        pending.pre_state,
                        pending.pre_history,
                        pending.pre_knowledge,
                        &mut self.rgsc_rng,
                    ) {
                        pushed_now += 1;
                    }
                }
            }
            slot.rgsc_cur_v_world = if v_now.is_finite() {
                Some((slot.episode_id, actor_now, v_now))
            } else {
                None
            };
        }
        Ok(pushed_now)
    }

    pub fn set_rgsc_restart_prob(&mut self, prob: f32) {
        let clamped = if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.cfg.rgsc_restart_prob = clamped;
        if clamped == 0.0 {
            for s in &mut self.slots {
                s.rgsc_cur_v_world = None;
                s.rgsc_pending = None;
            }
        }
    }

    pub fn rgsc_stats(&self) -> RgscStats {
        let mut det_skipped_rng = 0u64;
        let mut restarts = 0u64;
        let mut turn0_resets = 0u64;
        let mut restart_turn_sum = 0u64;
        let mut turn0_t10_games = 0u64;
        let mut turn0_t10_seats = 0u64;
        let mut turn0_t10_appeal_sum = 0i64;
        let mut turn0_t10_cons_sum = 0i64;
        for s in &self.slots {
            det_skipped_rng += s.rgsc_det_skipped_rng;
            restarts += s.rgsc_restarts;
            turn0_resets += s.turn0_resets;
            restart_turn_sum += s.rgsc_restart_turn_sum;
            turn0_t10_games += s.turn0_t10_games;
            turn0_t10_seats += s.turn0_t10_seats;
            turn0_t10_appeal_sum += s.turn0_t10_appeal_sum;
            turn0_t10_cons_sum += s.turn0_t10_cons_sum;
        }
        let mean_restart_turn = if restarts > 0 {
            (restart_turn_sum as f64) / (restarts as f64)
        } else {
            0.0
        };
        let denom_seats = turn0_t10_seats.max(1) as f64;
        let turn0_t10_appeal_mean = if turn0_t10_seats > 0 {
            (turn0_t10_appeal_sum as f64) / denom_seats
        } else {
            0.0
        };
        let turn0_t10_cons_mean = if turn0_t10_seats > 0 {
            (turn0_t10_cons_sum as f64) / denom_seats
        } else {
            0.0
        };
        RgscStats {
            enabled: self.cfg.rgsc_enabled(),
            restart_prob: self.cfg.rgsc_restart_prob,
            min_turn: self.cfg.rgsc_min_turn,
            max_turn: self.cfg.rgsc_max_turn,
            max_buf: self.rgsc_buf.max_buf(),
            prb_len: self.rgsc_buf.len(),
            pushed: self.rgsc_buf.pushed(),
            popped: self.rgsc_buf.popped(),
            det_skipped_rng,
            restarts,
            turn0_resets,
            mean_restart_turn,
            mean_prb_priority: self.rgsc_buf.mean_priority(),
            turn0_t10_games,
            turn0_t10_appeal_mean,
            turn0_t10_cons_mean,
        }
    }

    pub fn slot_snapshot_json(&self, slot_idx: usize, data: &GameData) -> Result<String, PpoError> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            PpoError::InvalidState(format!(
                "slot_idx {slot_idx} out of range [0, {})",
                self.slots.len()
            ))
        })?;
        Ok(slot.state.to_snapshot_json(data).to_string())
    }

    pub fn slot_is_rgsc_restart(&self, slot_idx: usize) -> Result<bool, PpoError> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            PpoError::InvalidState(format!(
                "slot_idx {slot_idx} out of range [0, {})",
                self.slots.len()
            ))
        })?;
        Ok(slot.is_rgsc_restart)
    }

    // ------------------------------------------------------------------------
    // Arkos 2.2 Universal Native `enc_v21u` + Multi-Gen (`v18 / v21`) Rollout API
    // ------------------------------------------------------------------------

    fn build_v21_opp_group_slices(groups: &[OppEncodedGroup]) -> (usize, usize, Vec<OppGroupSlice>) {
        let mut slices = Vec::with_capacity(groups.len());
        let mut n_off = 0usize;
        let mut m_off = 0usize;
        for g in groups {
            let n_end = n_off + g.n_states;
            let m_end = m_off + g.n_options;
            slices.push(OppGroupSlice {
                opp_id: g.opp_id,
                n_start: n_off,
                n_end,
                m_start: m_off,
                m_end,
            });
            n_off = n_end;
            m_off = m_end;
        }
        (n_off, m_off, slices)
    }

    /// Encode initial states with Learner in native `enc_v21u` 3-slab format and every active
    /// opponent group strictly isolated into its assigned `encoder_version ∈ {18, 21}`
    /// (`privileged = false` for ALL opponent groups).
    pub fn encode_initial_v21(
        &self,
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<V21InitialOutput, PpoError> {
        let priv_l = self.cfg.privileged;
        let opp_vers = &self.opp_encoder_versions;
        let max_seats = self.cfg.max_seats;
        let (learner_batch, opp_groups) = self.pool.install(|| {
            let l_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = self
                .cur_learner_slots
                .iter()
                .map(|&si| {
                    let s = &self.slots[si];
                    (&s.state, Some(&s.history), s.options.as_slice())
                })
                .collect();
            let lb = encode_batch_v21_slabs(&l_items, priv_l, pack_len, data);
            let og = encode_opp_groups_isolated(
                &self.slots,
                &self.cur_opp_slots,
                opp_vers,
                max_seats,
                pack_len,
                data,
            );
            (lb, og)
        });

        let (n_o, m_o, opp_slices) = Self::build_v21_opp_group_slices(&opp_groups);
        let meta = self.build_initial_meta(
            learner_batch.batch_size,
            learner_batch.total_options,
            learner_batch.pack_len,
            n_o,
            m_o,
            1,
            opp_slices,
            false,
        );
        Ok(V21InitialOutput {
            learner_batch,
            opp_groups,
            meta,
        })
    }

    /// Fused single-barrier `step + RGSC reset + native enc_v21u learner encode +
    /// isolated multi-gen (v18/v21) opponent encode`.
    pub fn step_and_encode_v21(
        &mut self,
        learner_actions: &[i32],
        opp_actions: &[i32],
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<V21StepOutput, PpoError> {
        let slot_actions = self.validate_dual_actions(learner_actions, opp_actions)?;

        let cfg = &self.cfg;
        let snap_ids = &self.opp_snap_ids;
        let opp_vers = &self.opp_encoder_versions;
        let max_seats = self.cfg.max_seats;
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, new_l_slots, new_o_slots, learner_batch, opp_groups) =
            self.pool.install(|| {
                let outcomes: Vec<SlotStepOutcome> = slots
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, slot)| slot.step_one(slot_actions[i], cfg, snap_ids, data))
                    .collect();

                if cfg.rgsc_enabled() {
                    finish_rgsc_resets(slots, cfg, snap_ids, rgsc_buf, rgsc_rng, data);
                }

                let mut new_l = Vec::with_capacity(slots.len());
                let mut new_o = Vec::with_capacity(slots.len());
                for (i, slot) in slots.iter().enumerate() {
                    if slot.active_policy() == 0 {
                        new_l.push(i);
                    } else {
                        new_o.push(i);
                    }
                }
                new_o.sort_unstable_by_key(|&si| (slots[si].active_policy(), si));

                let l_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = new_l
                    .iter()
                    .map(|&si| {
                        let s = &slots[si];
                        (&s.state, Some(&s.history), s.options.as_slice())
                    })
                    .collect();
                let lb = encode_batch_v21_slabs(&l_items, cfg.privileged, pack_len, data);
                let og = encode_opp_groups_isolated(
                    slots,
                    &new_o,
                    opp_vers,
                    max_seats,
                    pack_len,
                    data,
                );
                (outcomes, new_l, new_o, lb, og)
            });

        self.cur_learner_slots = new_l_slots;
        self.cur_opp_slots = new_o_slots;
        let mut meta = self.assemble_step_meta(outcomes, false);
        let (n_o, m_o, opp_slices) = Self::build_v21_opp_group_slices(&opp_groups);
        meta.n_l = learner_batch.batch_size;
        meta.m_l = learner_batch.total_options;
        meta.pack_l = learner_batch.pack_len;
        meta.n_o = n_o;
        meta.m_o = m_o;
        meta.pack_o = 1;
        meta.opp_groups = opp_slices;
        Ok(V21StepOutput {
            learner_batch,
            opp_groups,
            meta,
        })
    }

    /// Encode ALL `n_envs` slots state-only in native `enc_v21u` 3-slab format (skipping options)
    /// for end-of-rollout `V_world` bootstrap.
    pub fn encode_all_for_bootstrap_v21(
        &self,
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<(EncodedBatchV21Slabs, BootstrapMeta), PpoError> {
        let priv_l = self.cfg.privileged;
        let empty_opts: &[ActionKey] = &[];
        let batch = self.pool.install(|| {
            let items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = self
                .slots
                .iter()
                .map(|s| (&s.state, Some(&s.history), empty_opts))
                .collect();
            encode_batch_v21_slabs(&items, priv_l, pack_len, data)
        });
        let meta = self.build_bootstrap_meta(batch.batch_size, batch.pack_len);
        Ok((batch, meta))
    }

    /// Exact multi-seat (`2P / 3P / 4P`) state-only bootstrap encoder in native `enc_v21u` 3-slab
    /// format: encodes every learner-controlled seat `(slot, seat)` across all `n_envs` slots
    /// (all `0..n_p` seats for `SelfPlay`; `learner_seat` for `VsOpponent`) using canonical `Turn`
    /// perspective for non-acting seats (`encode_batch_v21_slabs_as_seats`).
    pub fn encode_multiseat_bootstrap_v21(
        &self,
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<(EncodedBatchV21Slabs, MultiSeatBootstrapMeta), PpoError> {
        let priv_l = self.cfg.privileged;
        let (row_slots, row_seats, actor, n_players, is_turn, crossed_opp_turn, episode_id, turn_number) =
            self.collect_multiseat_rows();
        let batch = self.pool.install(|| {
            let items: Vec<(&GameState, Option<&PublicHistoryTracker>, usize)> = row_slots
                .iter()
                .zip(row_seats.iter())
                .map(|(&si, &seat)| {
                    let s = &self.slots[si as usize];
                    (&s.state, Some(&s.history), seat as usize)
                })
                .collect();
            encode_batch_v21_slabs_as_seats(&items, priv_l, pack_len, data)
        });
        let meta = MultiSeatBootstrapMeta {
            n_rows: batch.batch_size,
            pack_len: batch.pack_len,
            row_slots,
            row_seats,
            n_envs: self.slots.len(),
            actor,
            n_players,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
        };
        Ok((batch, meta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_encode::v21::PRIV_FP16_STRIDE;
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
        let err = {
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&vec![99999i32; n], &mut sb, &mut ob, gd)
                .unwrap_err()
        };
        assert!(matches!(err, PpoError::InvalidAction(_)));
        assert_eq!(env.stats().total_decisions, 0);

        let mut tiny = OwnedBufs::new(n, 4, true, true);
        let ok_acts = vec![0i32; n];
        let err2 = {
            let (mut sb, mut ob) = tiny.as_parts();
            env.step_and_encode_into(&ok_acts, &mut sb, &mut ob, gd)
                .unwrap_err()
        };
        assert!(matches!(err2, PpoError::BufferTooSmall(_)));
        assert_eq!(env.stats().total_decisions, n as u64);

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

        for &m in &pool {
            if !m.has_twin_side() {
                assert!(
                    (weights[pool.iter().position(|&x| x == m).unwrap()] - (1.0 / 17.0)).abs()
                        < 1e-6
                );
            } else {
                assert!(
                    (weights[pool.iter().position(|&x| x == m).unwrap()] - (1.0 / 34.0)).abs()
                        < 1e-6
                );
            }
        }
        assert_eq!(MapId::Plan1.family_id(), MapId::Plan1a.family_id());
        assert_eq!(
            MapId::Plan1.v19_mechanic_bits(),
            MapId::Plan1a.v19_mechanic_bits()
        );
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
                assert!((0.023..=0.036).contains(&p));
            } else {
                assert!((0.051..=0.067).contains(&p));
            }
        }
        for &fc in &fam_counts {
            let fp = fc as f64 / total;
            assert!((0.051..=0.067).contains(&fp));
        }
    }

    #[test]
    fn hybrid_rank_outcomes_zero_sum_and_exact_ties() {
        let (o, m, r) = hybrid_rank_outcomes_and_margins(&[25, 10], &[2, 3]);
        assert_eq!(&o[..2], &[1.0, -1.0]);
        assert_eq!(&m[..2], &[15.0, -15.0]);
        assert_eq!(&r[..2], &[1.0, 2.0]);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[20, 20], &[2, 2]);
        assert_eq!(&o[..2], &[0.0, 0.0]);
        let (o, _, _) = hybrid_rank_outcomes_and_margins(&[20, 20], &[2, 4]);
        assert_eq!(&o[..2], &[-1.0, 1.0]);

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

        let (o, m, r) = hybrid_rank_outcomes_and_margins(&[40, 30, 20, 10], &[3, 2, 1, 0]);
        assert!((o[0] - 1.0).abs() < 1e-6);
        assert!((o[1] - (-1.0 / 15.0)).abs() < 1e-6);
        assert!((o[2] - (-5.0 / 15.0)).abs() < 1e-6);
        assert!((o[3] - (-9.0 / 15.0)).abs() < 1e-6);
        assert!((o[0] + o[1] + o[2] + o[3]).abs() < 1e-6);
        assert_eq!(&m[..4], &[10.0, -10.0, -20.0, -30.0]);
        assert_eq!(&r[..4], &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn universal_v21_mixed_2p_3p_4p_isolated_opponents_rgsc_and_multiseat_bootstrap() {
        let gd = game_data();
        let all25 = MapId::ALL_25.to_vec();
        let mw = MapId::family_balanced_weights(&all25);
        let cfg = PpoEnvConfig {
            n_envs: 24,
            base_seed: 20390001,
            num_threads: 4,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: all25,
            map_weights: mw,
            asym_selfplay_prob: 0.30,
            asym_excluded_maps: vec![MapId::Map0, MapId::PlanA],
            max_seats: 4,
            player_count_probs: [0.40, 0.30, 0.30],
            ruleset_probs: [0.55, 0.15, 0.20, 0.10],
            promo_probs: [0.25, 0.15, 0.15, 0.45],
            rgsc_restart_prob: 0.25,
            rgsc_min_turn: 2,
            rgsc_max_turn: 25,
            rgsc_max_buf: 256,
            enc_v21: true,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        env.set_opp_encoder_version(1, 18).unwrap();
        env.set_opp_encoder_version(2, 21).unwrap();
        assert_eq!(env.opp_encoder_version(1), 18);
        assert_eq!(env.opp_encoder_version(2), 21);
        env.set_group_fractions(&[(1, 0.25), (2, 0.25)], true)
            .unwrap();
        assert!(env.has_vs_opponent_slots());

        let init = env.encode_initial_v21(None, gd).unwrap();
        assert_eq!(init.meta.n_l + init.meta.n_o, 24);
        assert!(init.learner_batch.privileged);

        let mut cur_l_counts = init.learner_batch.opt_counts.clone();
        let mut cur_o_counts: Vec<i32> = Vec::new();
        for g in &init.opp_groups {
            match &g.batch {
                OppGroupBatch::V18(b) => {
                    assert_eq!(g.encoder_version, 18);
                    assert!(!b.config.privileged);
                    assert!(b.priv_sets.iter().all(|&x| x == 0));
                    assert!(b.priv_scalars.iter().all(|&x| x == 0.0));
                    cur_o_counts.extend_from_slice(&b.counts);
                }
                OppGroupBatch::V21(b) => {
                    assert_eq!(g.encoder_version, 21);
                    assert!(!b.privileged && b.priv_sets.is_empty());
                    cur_o_counts.extend_from_slice(&b.opt_counts);
                }
            }
        }

        let mut saw_2p = false;
        let mut saw_3p = false;
        let mut saw_4p = false;
        let mut saw_opp_v18 = false;
        let mut saw_opp_v21 = false;
        let mut rng: u64 = 0x1122_3344_5566_7788;

        for step in 0..160 {
            let v_dummy: Vec<f32> = (0..cur_l_counts.len())
                .map(|i| (((step + i) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let _ = env.record_v_world(&v_dummy).unwrap();
            let l_acts: Vec<i32> = cur_l_counts
                .iter()
                .map(|&c| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (rng as usize % (c as usize).max(1)) as i32
                })
                .collect();
            let o_acts: Vec<i32> = cur_o_counts
                .iter()
                .map(|&c| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (rng as usize % (c as usize).max(1)) as i32
                })
                .collect();
            let out = env.step_and_encode_v21(&l_acts, &o_acts, None, gd).unwrap();
            assert_eq!(out.meta.n_l + out.meta.n_o, 24);
            // RT-84 contract: 3P/4P rows in privileged learner batch MUST have zeroed priv_slab!
            for (bi, &np) in out.meta.next_n_players.iter().enumerate() {
                if np == 2 {
                    saw_2p = true;
                } else if np == 3 {
                    saw_3p = true;
                } else if np == 4 {
                    saw_4p = true;
                }
                if np >= 3 {
                    let ps = &out.learner_batch.priv_sets
                        [bi * V::PRIV_SLOTS..(bi + 1) * V::PRIV_SLOTS];
                    let pfp = &out.learner_batch.priv_fp16_slab
                        [bi * PRIV_FP16_STRIDE..(bi + 1) * PRIV_FP16_STRIDE];
                    assert!(ps.iter().all(|&x| x == 0), "3P/4P priv_sets must be 0");
                    assert!(pfp.iter().all(|&x| x == 0), "3P/4P priv_fp16 must be 0");
                }
            }
            cur_l_counts = out.learner_batch.opt_counts.clone();
            cur_o_counts.clear();
            for g in &out.opp_groups {
                match &g.batch {
                    OppGroupBatch::V18(b) => {
                        saw_opp_v18 = true;
                        assert!(
                            !b.config.privileged
                                && b.priv_sets.iter().all(|&x| x == 0)
                                && b.priv_scalars.iter().all(|&x| x == 0.0)
                        );
                        cur_o_counts.extend_from_slice(&b.counts);
                    }
                    OppGroupBatch::V21(b) => {
                        saw_opp_v21 = true;
                        assert!(!b.privileged && b.priv_sets.is_empty());
                        cur_o_counts.extend_from_slice(&b.opt_counts);
                    }
                }
            }
        }
        assert!(saw_2p && saw_3p && saw_4p, "expected 2P/3P/4P mix!");
        assert!(saw_opp_v18 && saw_opp_v21, "expected both v18 and v21 opp groups!");

        let (b_all, bm_all) = env.encode_all_for_bootstrap_v21(None, gd).unwrap();
        assert_eq!(b_all.batch_size, 24);
        assert_eq!(bm_all.n_envs, 24);
        assert_eq!(bm_all.n_players.len(), 24);

        let (b_ms, bm_ms) = env.encode_multiseat_bootstrap_v21(None, gd).unwrap();
        assert!(bm_ms.n_rows > 24 && bm_ms.n_rows <= 24 * 4);
        assert_eq!(b_ms.batch_size, bm_ms.n_rows);
        assert_eq!(b_ms.total_options, 0);
        assert_eq!(bm_ms.row_slots.len(), bm_ms.n_rows);
        assert_eq!(bm_ms.row_seats.len(), bm_ms.n_rows);
    }
}
