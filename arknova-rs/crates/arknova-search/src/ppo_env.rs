//! High-throughput pure-Rust Vectorized PPO Environment (`PpoVecEnv`) targeting
//! `>= 200k-500k dec/s` CPU `step + v18/packed encode` with zero per-step buffer allocation,
//! single-barrier fused Rayon execution, exact multi-frame `turn_gae` metadata,
//! `MAX_DECISIONS` truncation safety, `episode_id`-tagged `VsOpponent` delayed terminals,
//! idempotent `BufferTooSmall` retry safety, and full behavioral audit statistics.

use crate::eval_match::AuditSeatStats;
use crate::rgsc_buffer::{
    is_deterministic_transition, is_rgsc_candidate_step, rng_uniform_f32, RgscBuffer, RgscEntry,
    RgscStats,
};
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId, N_PLAYERS};
use arknova_core::public_events::{self, PublicEvent, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{
    encode_batch, encode_batch_packed_v20_into, encode_batch_v20, encode_v20_global, EncodeConfig,
    EncodedBatch, EncodedBatchV20, PackedOptionBuffers, PackedStateBuffers,
};
use arknova_encode::v21::{encode_batch_v21_slabs, EncodedBatchV21Slabs};
use arknova_encode::vocab::V20_GLOBAL_DIM;
use rayon::prelude::*;

/// Per-slot policy control mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotMode {
    /// Both Seat 0 and Seat 1 are controlled by the learner (`policy_id = 0`).
    SelfPlay,
    /// `learner_seat` (`0` or `1`) is controlled by learner (`0`); opponent seat uses `opp_id >= 1`.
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
    /// Maps excluded from asymmetric self-play (forced 100% mirror, never sampled as `m1`, e.g. Tier-S `Map0`/`PlanA`).
    pub asym_excluded_maps: Vec<MapId>,
    /// Opt-in Track #4 realized break-income & development-potential auxiliary target capture.
    /// Default `false` -> zero overhead on standard runs.
    pub collect_inc_aux: bool,
    /// `Turn-stratified TTL=1 RGSC` counterfactual restart probability (`0.0` = OFF, 0.00e+00 bit-exact legacy path).
    pub rgsc_restart_prob: f32,
    /// Minimum per-player turn number (`players[actor].turns_taken`, inclusive) eligible for PRB capture.
    pub rgsc_min_turn: u16,
    /// Maximum per-player turn number (`players[actor].turns_taken`, inclusive) eligible for PRB capture.
    pub rgsc_max_turn: u16,
    /// Maximum PRB entry capacity (`TTL = 1` single-pop eviction).
    pub rgsc_max_buf: usize,
    /// Opt-in Plan 1 public action history + opponent next-turn action target capture (`false` = zero overhead).
    pub collect_history: bool,
    /// Gate Turn-stratified TTL=1 RGSC midgame restarts strictly to `SelfPlay` slots (`true` default -> never contaminates `VsOpponent`).
    pub rgsc_selfplay_only: bool,
    /// Opt-in backward-compatible `v20` encoder suffix extensions (`false` default -> bit-identical `v18+v19`).
    pub enc_v20: bool,
    /// RT-62: randomize 2-player simultaneous-frame submission order (`action_draft`, `setup_keep`,
    /// `discard_hand`, `discard_final`) 50/50 so models learn both Seat-0-first and Seat-1-first
    /// simultaneous pre-commit states (eliminating `bring_simultaneous_to_top(1)` +6.4% OOD shortcut).
    pub randomize_simultaneous_order: bool,
    /// Opt-in Arkos 2.2 native `enc_v21` 3-slab learner encoding (`false` default -> bit-identical `v18/v20`).
    /// When `true`, `PpoVecEnv::new` automatically enables `collect_history` and `v18_housing`.
    pub enc_v21: bool,
    /// Probability of restarting a completed eligible slot from `search_rgsc_buf` (capped at `<= 0.50`
    /// so `>= 50%` Turn-0 full games are strictly preserved; `0.0` default -> zero extra RNG calls,
    /// `0.00e+00` bit-identical to legacy 2D-RGSC).
    pub search_rgsc_prob: f32,
    /// Minimum per-player turn number (`players[actor].turns_taken`, inclusive) for `search_rgsc_buf` strata.
    pub search_rgsc_min_turn: u16,
    /// Maximum per-player turn number (`players[actor].turns_taken`, inclusive) for `search_rgsc_buf` strata.
    pub search_rgsc_max_turn: u16,
    /// Maximum entry capacity for `search_rgsc_buf` (`TTL = 1`, 2D `(turn_stratum, map_id)` stratified).
    pub search_rgsc_max_buf: usize,
}

impl PpoEnvConfig {
    #[inline]
    pub fn rgsc_enabled(&self) -> bool {
        self.rgsc_restart_prob > 0.0 || self.search_rgsc_prob > 0.0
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
            rgsc_restart_prob: 0.0,
            rgsc_min_turn: 12,
            rgsc_max_turn: 30,
            rgsc_max_buf: 16384,
            collect_history: false,
            rgsc_selfplay_only: true,
            enc_v20: false,
            randomize_simultaneous_order: true,
            enc_v21: false,
            search_rgsc_prob: 0.0,
            search_rgsc_min_turn: 10,
            search_rgsc_max_turn: 28,
            search_rgsc_max_buf: 8192,
        }
    }
}

/// Fail-closed check rejecting any `v7_turbo` source tag in Arkos 2.2 Search-RGSC ingestion.
#[inline]
pub fn is_forbidden_rgsc_source_tag(tag: &str) -> bool {
    let low = tag.to_ascii_lowercase();
    low.contains("v7_turbo") || low.contains("v7turbo")
}

/// Telemetry snapshot for Search-State-Seeded 2D-RGSC (`search_rgsc_buf`).
#[derive(Copy, Clone, Debug)]
pub struct SearchRgscStats {
    pub prob: f32,
    pub min_turn: u16,
    pub max_turn: u16,
    pub max_buf: usize,
    pub buf_len: usize,
    pub pushed: u64,
    pub popped: u64,
    pub restarts: u64,
    pub turn0_resets: u64,
    pub source_rejected: u64,
    pub map_counts: [u64; MapId::COUNT],
}

/// Strictly isolated per-generation opponent batch (always `privileged = false`).
pub enum OppGroupBatch {
    V18(EncodedBatch),
    V20 {
        batch: EncodedBatchV20,
        pub_history: Vec<f32>,
    },
    V21(EncodedBatchV21Slabs),
}

/// One opponent group's isolated encoded batch inside Three-Generation (`v18/v20/v21`) rollout.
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
/// `VsOpponent` slots with ZERO off-by-one and ZERO cross-episode bleed!
///
/// Output values are strictly in `{-1, 0, 1, 2, 3, 4}`:
/// - `0..=4`: `ActionKind` (`Animals / Build / Cards / Association / Sponsors`) of opponent's
///   IMMEDIATE NEXT `Frame::Turn` `Act` strictly after step `t` in the same episode.
/// - `-1`: opponent's next `Frame::Turn` was `XToken` (`-2`), or the episode ended/truncated/rollout
///   ended before opponent took a `Frame::Turn`.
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
    pub scores: [i32; 2],
    pub winners: Vec<u8>,
    pub decisions: u32,
    pub truncated: bool,
    pub is_rgsc_restart: bool,
    pub rgsc_start_turn: u16,
    pub t10_appeal: [i16; 2],
    pub t10_cons: [i16; 2],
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
    pub opp_groups: Vec<OppGroupSlice>,
    pub actor: Vec<u8>,
    pub is_turn: Vec<u8>,
    pub crossed_opp_turn: Vec<u8>,
    pub episode_id: Vec<u64>,
    pub turn_number: Vec<i16>,
    pub is_rgsc_restart: Vec<u8>,
    pub pub_history: Option<Vec<f32>>,
    pub opp_pub_history: Option<Vec<f32>>,
    pub v20_global: Option<Vec<f32>>,
    pub opp_v20_global: Option<Vec<f32>>,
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
    pub pub_history: Option<Vec<f32>>,
    pub v20_global: Option<Vec<f32>>,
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
    pub next_is_turn: Vec<u8>,
    pub next_crossed_opp_turn: Vec<u8>,
    pub next_episode_id: Vec<u64>,
    pub next_turn_number: Vec<i16>,
    pub next_is_rgsc_restart: Vec<u8>,
    pub next_pub_history: Option<Vec<f32>>,
    pub next_opp_pub_history: Option<Vec<f32>>,
    pub next_v20_global: Option<Vec<f32>>,
    pub next_opp_v20_global: Option<Vec<f32>>,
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
    forced_turn_by_seat: [i8; 2],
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
    let mut forced_turn_by_seat = [-1i8; 2];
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
            let s = (cur_actor as usize).min(1);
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

#[inline]
fn is_simultaneous_kind(kind: &str) -> bool {
    matches!(
        kind,
        "action_draft" | "setup_keep" | "discard_hand" | "discard_final"
    )
}

#[inline]
fn is_two_seat_simultaneous_top(state: &GameState) -> bool {
    let n = state.stack.len();
    if state.over || n < 2 {
        return false;
    }
    let top = &state.stack[n - 1];
    let prev = &state.stack[n - 2];
    let tk = top.kind_str();
    is_simultaneous_kind(tk) && tk == prev.kind_str() && top.player() != prev.player()
}

#[inline]
fn fresh_knowledge() -> [PublicKnowledgeTracker; N_PLAYERS] {
    [
        PublicKnowledgeTracker::new_for_players(0, N_PLAYERS as u8),
        PublicKnowledgeTracker::new_for_players(1, N_PLAYERS as u8),
    ]
}

struct RgscPending {
    episode_id: u64,
    actor: u8,
    v_prev: f32,
    turn: u16,
    pre_state: GameState,
    pre_history: PublicHistoryTracker,
    pre_knowledge: [PublicKnowledgeTracker; N_PLAYERS],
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
    history: PublicHistoryTracker,
    knowledge: [PublicKnowledgeTracker; N_PLAYERS],
    sim_block_active: bool,
    is_rgsc_restart: bool,
    rgsc_start_turn: u16,
    t10_done: [bool; 2],
    t10_recorded: bool,
    t10_appeal: [i16; 2],
    t10_cons: [i16; 2],
    rgsc_cur_v_world: Option<(u64, u8, f32)>,
    rgsc_pending: Option<RgscPending>,
    needs_rgsc_reset: bool,
    rgsc_det_skipped_rng: u64,
    rgsc_restarts: u64,
    turn0_resets: u64,
    rgsc_restart_turn_sum: u64,
    turn0_t10_games: u64,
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
    episode_id: u64,
    done: u8,
    truncated: u8,
    outcome_actor: f32,
    vp_margin_actor: f32,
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

    /// RT-62: on fresh entry into a 2-seat simultaneous block (`action_draft`, `setup_keep`,
    /// `discard_hand`, `discard_final`), flip the top two seat frames with 50% probability so
    /// both Seat-0-first and Seat-1-first simultaneous pre-commit states are sampled symmetrically.
    fn apply_simultaneous_order_flip(&mut self, cfg: &PpoEnvConfig, data: &GameData) {
        if !is_two_seat_simultaneous_top(&self.state) {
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
        let h = Self::mix_u64(
            cfg.base_seed
                ^ ((self.slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (self.game_seq.wrapping_mul(0xD1B5_4A32_D192_ED03))
                ^ ((self.game_decisions as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((self.state.stack.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
        );
        if (h & 1) == 1 {
            let n = self.state.stack.len();
            self.state.stack.swap(n - 1, n - 2);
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
            if !is_two_seat_simultaneous_top(&self.state) {
                self.sim_block_active = false;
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
        let mut history = PublicHistoryTracker::new();
        let mut knowledge = fresh_knowledge();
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
            t10_done: [false, false],
            t10_recorded: false,
            t10_appeal: [0, 0],
            t10_cons: [0, 0],
            rgsc_cur_v_world: None,
            rgsc_pending: None,
            needs_rgsc_reset: false,
            rgsc_det_skipped_rng: 0,
            rgsc_restarts: 0,
            turn0_resets: 0,
            rgsc_restart_turn_sum: 0,
            turn0_t10_games: 0,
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
        let (is_selfplay, learner_seat, opp_id, opp_snap_id) = match self.mode {
            SlotMode::SelfPlay => (true, 0, 0, 0),
            SlotMode::VsOpponent {
                learner_seat,
                opp_id,
                opp_snap_id,
            } => (false, learner_seat, opp_id, opp_snap_id),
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
            opp_snap_id,
            scores,
            winners,
            decisions: self.game_decisions,
            truncated,
            is_rgsc_restart: self.is_rgsc_restart,
            rgsc_start_turn: self.rgsc_start_turn,
            t10_appeal: self.t10_appeal,
            t10_cons: self.t10_cons,
            seats: [
                collect_audit_seat(&self.state, 0, data),
                collect_audit_seat(&self.state, 1, data),
            ],
        });
    }

    fn advance_episode_header(&mut self, opp_snap_ids: &[u32; 256]) {
        self.game_seq += 1;
        self.episode_id = self.episode_id.wrapping_add(self.n_envs as u64);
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
                        learner_seat,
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
            // Alternate seats 50/50 on every reset for exact first/second-player symmetry,
            // and stamp the latest active `opp_snap_id` for zero-contamination WR attribution!
            self.mode = SlotMode::VsOpponent {
                learner_seat: 1 - learner_seat,
                opp_id,
                opp_snap_id: opp_snap_ids[opp_id as usize],
            };
        }
    }

    fn reset_game(&mut self, cfg: &PpoEnvConfig, opp_snap_ids: &[u32; 256], data: &GameData) {
        self.advance_episode_header(opp_snap_ids);
        self.game_seed = Self::derive_seed(cfg.base_seed, self.slot_id, self.game_seq);
        let seat_maps = Self::pick_seat_maps(self.slot_id, self.game_seq, self.mode, cfg);
        let mut state =
            engine::new_game_with_seat_maps(self.game_seed, seat_maps, data, cfg.use_py_rng);
        self.history.reset();
        self.knowledge = fresh_knowledge();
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
        self.t10_done = [false, false];
        self.t10_recorded = false;
        self.t10_appeal = [0, 0];
        self.t10_cons = [0, 0];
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
        knowledge: [PublicKnowledgeTracker; N_PLAYERS],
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
        self.t10_done = [true, true]; // RGSC mid-game continuations are excluded from Turn-0 T10 health!
        self.t10_recorded = true;
        self.t10_appeal = [0, 0];
        self.t10_cons = [0, 0];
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
        let selfplay_rgsc_capture = cfg.rgsc_restart_prob > 0.0;
        let pre_rgsc_snap = if selfplay_rgsc_capture && was_policy == 0 {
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
        // Independent Turn-0 opening health capture (per-seat first crossing of `turns_taken >= 10`,
        // matching `eval_match.rs:210`!)
        if !self.is_rgsc_restart {
            for s in 0..2 {
                if !self.t10_done[s] && self.state.players[s].turns_taken >= 10 {
                    self.t10_done[s] = true;
                    self.t10_appeal[s] = self.state.players[s].appeal as i16;
                    self.t10_cons[s] = self.state.players[s].conservation as i16;
                }
            }
            if !self.t10_recorded && self.t10_done[0] && self.t10_done[1] {
                self.t10_recorded = true;
                self.turn0_t10_games += 1;
                self.turn0_t10_appeal_sum +=
                    (self.t10_appeal[0] as i64) + (self.t10_appeal[1] as i64);
                self.turn0_t10_cons_sum +=
                    (self.t10_cons[0] as i64) + (self.t10_cons[1] as i64);
            }
        }

        let is_over = self.state.over;
        let is_trunc = !is_over && (tr.options.is_empty() || self.game_decisions >= max_decisions);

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
                // Opponent stepped in VsOpponent mode -> do not resolve single-step learner TD across opp moves
                self.rgsc_pending = None;
            }
        }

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
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                let forced_opp_turn = if collect_hist {
                    tr.forced_turn_by_seat[1 - (actor as usize).min(1)]
                } else {
                    -1
                };
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                let forced_opp_turn = if collect_hist {
                    tr.forced_turn_by_seat[1 - (actor as usize).min(1)]
                } else {
                    -1
                };
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                    pub_history: pre_pub_history,
                    turn_action: step_turn_act,
                    forced_opp_turn,
                }))
            } else {
                self.options = tr.options;
                // Record whether an opponent forced frame was crossed right after this learner move
                self.crossed_opp_since_learner = tr.crossed_opp_turn;
                self.apply_simultaneous_order_flip(cfg, data);
                let forced_opp_turn = if collect_hist {
                    tr.forced_turn_by_seat[1 - (actor as usize).min(1)]
                } else {
                    -1
                };
                SlotStepOutcome::Learner(Box::new(LearnerStepOut {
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
                    pub_history: pre_pub_history,
                    turn_action: step_turn_act,
                    forced_opp_turn,
                }))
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
            let opp_turn = if collect_hist && self.has_open_learner_step {
                let eff_act = if step_turn_act != -1 {
                    step_turn_act
                } else {
                    tr.forced_turn_by_seat[(actor as usize).min(1)]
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
                if rgsc_on && (!cfg.rgsc_selfplay_only || self.next_episode_is_selfplay()) {
                    self.needs_rgsc_reset = true;
                } else {
                    self.reset_game(cfg, opp_snap_ids, data);
                    self.turn0_resets += 1;
                }
                SlotStepOutcome::Opp { delayed: dt, opp_break, opp_turn }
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
                SlotStepOutcome::Opp { delayed: dt, opp_break, opp_turn }
            } else {
                self.options = tr.options;
                // `crossed_opp_since_learner` stays true until learner acts next!
                self.apply_simultaneous_order_flip(cfg, data);
                SlotStepOutcome::Opp { delayed: None, opp_break, opp_turn }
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

/// Deterministically assign slots to multiple `opp_id >= 1` groups (remainder = `SelfPlay`),
/// alternating `learner_seat` 50/50 within each group. `opp_snap_id=0` defers snap stamping to reset time
/// unless `immediate=true`, in which case `opp_snap_ids[opp_id]` is stamped directly.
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

/// Compute contiguous `opp_id` slice boundaries and rewrite `opp_opt_buf.option_owner`
/// in-place to group-local 0-based indices `[0..(n_end - n_start))` for every group.
/// Precondition: `opp_slot_indices` is sorted by `(active_policy(), slot_id)`.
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

/// Resolve deferred resets on completed/truncated slots when `Turn-stratified TTL=1 RGSC`
/// (and/or Search-State-Seeded 2D-RGSC) is enabled.
/// Runs serially over ONLY the `~1-5` finished slots inside the same Rayon `pool.install`
/// barrier before encoding -> zero lock contention and strict `TTL = 1` + re-determinization!
#[allow(dead_code)]
fn finish_rgsc_resets(
    slots: &mut [PpoSlot],
    cfg: &PpoEnvConfig,
    opp_snap_ids: &[u32; 256],
    rgsc_buf: &mut RgscBuffer,
    rgsc_rng: &mut GameRng,
    data: &GameData,
) {
    finish_rgsc_resets_with_search(
        slots,
        cfg,
        opp_snap_ids,
        rgsc_buf,
        None,
        None,
        None,
        rgsc_rng,
        data,
    );
}

#[allow(clippy::too_many_arguments)]
fn finish_rgsc_resets_with_search(
    slots: &mut [PpoSlot],
    cfg: &PpoEnvConfig,
    opp_snap_ids: &[u32; 256],
    rgsc_buf: &mut RgscBuffer,
    mut search_rgsc_buf: Option<&mut RgscBuffer>,
    mut search_restarts: Option<&mut u64>,
    mut search_map_counts: Option<&mut [u64; MapId::COUNT]>,
    rgsc_rng: &mut GameRng,
    data: &GameData,
) {
    for slot in slots.iter_mut() {
        if !slot.needs_rgsc_reset {
            continue;
        }
        slot.needs_rgsc_reset = false;
        let can_rgsc = !cfg.rgsc_selfplay_only || slot.next_episode_is_selfplay();
        let (popped, from_search) = if can_rgsc {
            if cfg.search_rgsc_prob > 0.0 {
                let u = rng_uniform_f32(rgsc_rng);
                if u < cfg.search_rgsc_prob {
                    if let Some(sb) = search_rgsc_buf.as_deref_mut() {
                        if !sb.is_empty() {
                            (sb.pop_prioritized(rgsc_rng), true)
                        } else {
                            (None, false)
                        }
                    } else {
                        (None, false)
                    }
                } else if u < cfg.search_rgsc_prob + cfg.rgsc_restart_prob && !rgsc_buf.is_empty() {
                    (rgsc_buf.pop_prioritized(rgsc_rng), false)
                } else {
                    (None, false)
                }
            } else if !rgsc_buf.is_empty() && rng_uniform_f32(rgsc_rng) < cfg.rgsc_restart_prob {
                // Exact legacy RNG sequence when `search_rgsc_prob == 0.0` (0.00e+00 bit-identity).
                (rgsc_buf.pop_prioritized(rgsc_rng), false)
            } else {
                (None, false)
            }
        } else {
            (None, false)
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
            // Preserve exact hidden_reveal_epoch across constrained re-determinization.
            det_state.hidden_reveal_epoch = entry.state.hidden_reveal_epoch;
            // Non-actor seat's private final-discard deductions were invalidated by re-determinization
            // from `actor`'s perspective; keep public `opps[actor]` & `search_deck_bottom_misses`.
            let other = 1 - (actor as usize).min(1);
            entry_knowledge[other].self_discarded_final_bottom.clear();
            entry_knowledge[other].self_discarded_final_pile.clear();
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
                let map_idx = det_state.seat_maps[0] as usize;
                slot.advance_episode_header(opp_snap_ids);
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
                if from_search {
                    if let Some(cnt) = search_restarts.as_deref_mut() {
                        *cnt += 1;
                    }
                    if let Some(mc) = search_map_counts.as_deref_mut() {
                        if map_idx < mc.len() {
                            mc[map_idx] += 1;
                        }
                    }
                }
                continue;
            }
        }
        slot.reset_game(cfg, opp_snap_ids, data);
        slot.turn0_resets += 1;
    }
}

/// Encode sorted opponent slots (`cur_opp_slots`, sorted by `(opp_id, slot_id)`) into strictly
/// isolated per-generation batches (`encoder_version ∈ {18, 20, 21}`, ALWAYS `privileged = false`).
fn encode_opp_groups_isolated(
    slots: &[PpoSlot],
    cur_opp_slots: &[usize],
    opp_encoder_versions: &[u8; 256],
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
        let batch = match ver {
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
                (n_st, n_op, OppGroupBatch::V21(b21))
            }
            20 => {
                let enc_cfg = EncodeConfig {
                    max_seats: 2,
                    privileged: false,
                    compact_option_cells: true,
                    omit_option_effects: true,
                    v18_housing: true,
                };
                let items: Vec<(&GameState, &[ActionKey])> = group_slots
                    .iter()
                    .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                    .collect();
                let bv20 = encode_batch_v20(&items, enc_cfg, true, data);
                let mut ph = Vec::with_capacity(group_slots.len() * PUB_HISTORY_DIM);
                for &si in group_slots {
                    let s = &slots[si];
                    let mut row = [0.0f32; PUB_HISTORY_DIM];
                    s.history
                        .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                    ph.extend_from_slice(&row);
                }
                let n_st = bv20.base.batch_size;
                let n_op = bv20.base.total_options;
                (
                    n_st,
                    n_op,
                    OppGroupBatch::V20 {
                        batch: bv20,
                        pub_history: ph,
                    },
                )
            }
            _ => {
                // Generation 18 (`v18` production 4.5B / T_bu_20m, strictly `privileged = false`).
                let enc_cfg = EncodeConfig {
                    max_seats: 2,
                    privileged: false,
                    compact_option_cells: true,
                    omit_option_effects: true,
                    v18_housing: true,
                };
                let items: Vec<(&GameState, &[ActionKey])> = group_slots
                    .iter()
                    .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                    .collect();
                let bv18 = encode_batch(&items, enc_cfg, data);
                let n_st = bv18.batch_size;
                let n_op = bv18.total_options;
                (n_st, n_op, OppGroupBatch::V18(bv18))
            }
        };
        out.push(OppEncodedGroup {
            opp_id: oid,
            encoder_version: if matches!(ver, 18 | 20 | 21) { ver } else { 18 },
            slot_indices,
            n_states: batch.0,
            n_options: batch.1,
            batch: batch.2,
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
    /// Sorted by `(active_policy(), slot_id)` so each `opp_id` occupies a contiguous slice in `opp_buf`.
    cur_opp_slots: Vec<usize>,
    /// Per-`opp_id` current snapshot generation stamped onto newly reset `VsOpponent` episodes.
    opp_snap_ids: [u32; 256],
    /// Per-`opp_id` encoder generation (`18`, `20`, or `21`) for Three-Generation opponent isolation.
    opp_encoder_versions: [u8; 256],
    /// Saved `StepMeta` if `step_and_encode_*` stepped envs then hit `BufferTooSmall`; retrying
    /// `step_and_encode_*` with a resized buffer re-encodes WITHOUT double-stepping!
    pending_overflow_meta: Option<StepMeta>,
    /// `Turn-stratified TTL=1 RGSC` Prioritized Regret Buffer (`TTL = 1`, bounded capacity).
    rgsc_buf: RgscBuffer,
    /// Search-State-Seeded 2D-RGSC buffer (`T10-T28`, 25-map uniform stratified, `TTL = 1`).
    search_rgsc_buf: RgscBuffer,
    /// Cumulative restarts served from `search_rgsc_buf`.
    search_rgsc_restarts: u64,
    /// Cumulative fail-closed rejections of forbidden (`v7_turbo`) Search-RGSC seeds.
    search_rgsc_source_rejected: u64,
    /// Per-map restart histogram from `search_rgsc_buf` (`MapId::COUNT = 25`).
    search_rgsc_map_counts: [u64; MapId::COUNT],
    /// Deterministic RNG solely for PRB eviction/sampling, restart coin flips, and re-determinization.
    rgsc_rng: GameRng,
}

impl PpoVecEnv {
    pub fn new(mut cfg: PpoEnvConfig, data: &GameData) -> Self {
        assert!(cfg.n_envs > 0, "n_envs must be > 0");
        if cfg.enc_v21 {
            // `enc_v21` natively embeds `pub_history_v2` (130d), so history tracking MUST be live!
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        cfg.search_rgsc_prob = if cfg.search_rgsc_prob.is_finite() {
            cfg.search_rgsc_prob.clamp(0.0, 0.50)
        } else {
            0.0
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.num_threads.max(1))
            .build()
            .expect("failed to build PpoVecEnv rayon threadpool");
        let opp_snap_ids = [0u32; 256];
        let default_opp_ver: u8 = if cfg.enc_v21 {
            21
        } else if cfg.enc_v20 {
            20
        } else {
            18
        };
        let opp_encoder_versions = [default_opp_ver; 256];
        let modes = compute_pool_modes(cfg.n_envs, cfg.pool_fraction, 0);
        let slots: Vec<PpoSlot> = pool.install(|| {
            (0..cfg.n_envs)
                .into_par_iter()
                .map(|sid| PpoSlot::new(sid, cfg.n_envs, modes[sid], &cfg, data))
                .collect()
        });
        let n_envs = cfg.n_envs;
        let rgsc_buf = RgscBuffer::new_stratified(cfg.rgsc_max_buf, cfg.rgsc_min_turn, cfg.rgsc_max_turn);
        let search_rgsc_buf = RgscBuffer::new_stratified(
            cfg.search_rgsc_max_buf.max(1),
            cfg.search_rgsc_min_turn,
            cfg.search_rgsc_max_turn,
        );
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
            search_rgsc_buf,
            search_rgsc_restarts: 0,
            search_rgsc_source_rejected: 0,
            search_rgsc_map_counts: [0u64; MapId::COUNT],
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

    /// Record the live snapshot generation `snap_id` for `opp_id` (applied automatically on future
    /// episode resets so mid-game rotations NEVER contaminate WR attribution!).
    pub fn set_opp_snap_id(&mut self, opp_id: u8, snap_id: u32) {
        self.opp_snap_ids[opp_id as usize] = snap_id;
    }

    /// Assign an explicit encoder generation (`18`, `20`, or `21`) to opponent group `opp_id >= 1`
    /// for Three-Generation Opponent Encoding Isolation. Fails closed on any other version or `opp_id == 0`.
    pub fn set_opp_encoder_version(&mut self, opp_id: u8, ver: u8) -> Result<(), PpoError> {
        if opp_id == 0 {
            return Err(PpoError::InvalidAction(
                "opp_id must be >= 1 (0 is reserved for learner)".to_string(),
            ));
        }
        if !matches!(ver, 18 | 20 | 21) {
            return Err(PpoError::InvalidAction(format!(
                "unsupported opp encoder_version {ver}: expected one of {{18, 20, 21}}"
            )));
        }
        self.opp_encoder_versions[opp_id as usize] = ver;
        Ok(())
    }

    /// Read the configured encoder generation (`18`, `20`, or `21`) for `opp_id`.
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

    /// True iff ANY slot is currently in `VsOpponent` mode OR has a pending `VsOpponent` `next_mode`.
    /// Unlike `num_opp_slots()` (which only counts opponent-to-move slots on the current tick),
    /// this remains `true` on ticks where all in-flight `VsOpponent` slots are learner-to-move so
    /// the collector keeps routing through `step_and_encode_dual_into` until episodes drain cleanly.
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
        // Sort opponent slots by `(opp_id, slot_id)` for zero-copy contiguous per-group CSR slices.
        self.cur_opp_slots
            .sort_unstable_by_key(|&si| (self.slots[si].active_policy(), si));
    }

    /// Update the fraction of `VsOpponent` slots (`immediate=false` applies cleanly on next reset;
    /// `immediate=true` updates active modes right away — call `encode_initial_into` afterward).
    pub fn set_pool_fraction(&mut self, pool_fraction: f32, immediate: bool) {
        self.cfg.pool_fraction = pool_fraction.clamp(0.0, 1.0);
        let sid = if immediate { self.opp_snap_ids[1] } else { 0 };
        let modes = compute_pool_modes(self.cfg.n_envs, self.cfg.pool_fraction, sid);
        self.set_slot_modes(&modes, immediate)
            .expect("internal modes len mismatch");
    }

    /// Configure simultaneous multi-group `VsOpponent` fractions (e.g. `[(1, 0.20), (2, 0.10)]`),
    /// remainder = `SelfPlay`.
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

    /// Explicit per-slot mode configuration.
    pub fn set_slot_modes(&mut self, modes: &[SlotMode], immediate: bool) -> Result<(), PpoError> {
        if modes.len() != self.slots.len() {
            return Err(PpoError::InvalidState(format!(
                "modes len {} != n_envs {}",
                modes.len(),
                self.slots.len()
            )));
        }
        for (slot, &m_in) in self.slots.iter_mut().zip(modes.iter()) {
            let m = match m_in {
                SlotMode::VsOpponent {
                    learner_seat,
                    opp_id,
                    opp_snap_id,
                } if immediate && opp_snap_id == 0 => SlotMode::VsOpponent {
                    learner_seat,
                    opp_id,
                    opp_snap_id: self.opp_snap_ids[opp_id as usize],
                },
                other => other,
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

    /// Cleanly reset a specified subset of slot indices (e.g. for zero-bias env staggering),
    /// refreshing learner/opponent partitions. Does NOT push completed audits or increment game stats.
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
            // Deduplicate via boolean mask so Rayon parallel mut iteration has zero aliasing.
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

    /// Zero all cumulative counters and drop all pending audits (call after warmup staggering).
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
            s.turn0_t10_appeal_sum = 0;
            s.turn0_t10_cons_sum = 0;
            s.audits.clear();
        }
        self.search_rgsc_restarts = 0;
        self.search_rgsc_source_rejected = 0;
        self.search_rgsc_map_counts = [0u64; MapId::COUNT];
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
            v18_housing: self.cfg.v18_housing || self.cfg.enc_v20,
        }
    }

    #[inline]
    fn opp_enc_cfg(&self) -> EncodeConfig {
        EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing || self.cfg.enc_v20,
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

        let enc_v20 = self.cfg.enc_v20;
        let (l_res, o_res, opp_groups) = self.pool.install(|| -> Result<_, PpoError> {
            let l_items: Vec<(&GameState, &[ActionKey])> = self
                .cur_learner_slots
                .iter()
                .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                .collect();
            let lr = encode_batch_packed_v20_into(
                &l_items,
                l_cfg,
                enc_v20,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
                None,
            )
            .map_err(PpoError::BufferTooSmall)?;

            let (or, og) = if let Some((osb, oob)) = opp_bufs {
                let o_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_opp_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let res = encode_batch_packed_v20_into(
                    &o_items,
                    o_cfg,
                    enc_v20,
                    data,
                    osb,
                    Some(oob),
                    None,
                )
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

        let n_l = self.cur_learner_slots.len();
        let mut learner_slots = Vec::with_capacity(n_l);
        let mut actor = Vec::with_capacity(n_l);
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
        let mut v20_global = if enc_v20 {
            Some(Vec::with_capacity(n_l * V20_GLOBAL_DIM))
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
            if let Some(ref mut vg) = v20_global {
                let mut row = [0.0f32; V20_GLOBAL_DIM];
                encode_v20_global(&s.state, data, &mut row);
                vg.extend_from_slice(&row);
            }
            if let Some(ref mut bcs) = boot_cur_stats {
                bcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut bip) = boot_in_break_phase2 {
                bip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let n_o = self.cur_opp_slots.len();
        let mut opp_pub_history = if self.cfg.collect_history {
            Some(Vec::with_capacity(n_o * PUB_HISTORY_DIM))
        } else {
            None
        };
        let mut opp_v20_global = if enc_v20 {
            Some(Vec::with_capacity(n_o * V20_GLOBAL_DIM))
        } else {
            None
        };
        if opp_pub_history.is_some() || opp_v20_global.is_some() {
            for &si in &self.cur_opp_slots {
                let s = &self.slots[si];
                if let Some(ref mut oph) = opp_pub_history {
                    let mut row = [0.0f32; PUB_HISTORY_DIM];
                    s.history
                        .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                    oph.extend_from_slice(&row);
                }
                if let Some(ref mut ovg) = opp_v20_global {
                    let mut row = [0.0f32; V20_GLOBAL_DIM];
                    encode_v20_global(&s.state, data, &mut row);
                    ovg.extend_from_slice(&row);
                }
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
            opp_groups,
            actor,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            is_rgsc_restart,
            pub_history,
            opp_pub_history,
            v20_global,
            opp_v20_global,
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
        let enc_v20 = self.cfg.enc_v20;
        let empty_opts: &[ActionKey] = &[];
        let res = self.pool.install(|| {
            let items: Vec<(&GameState, &[ActionKey])> =
                self.slots.iter().map(|s| (&s.state, empty_opts)).collect();
            encode_batch_packed_v20_into(&items, cfg, enc_v20, data, state_buf, None, None)
                .map_err(PpoError::BufferTooSmall)
        })?;

        let n = self.slots.len();
        let mut actor = Vec::with_capacity(n);
        let mut is_turn = Vec::with_capacity(n);
        let mut crossed_opp_turn = Vec::with_capacity(n);
        let mut episode_id = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);
        let mut pub_history = if self.cfg.collect_history {
            Some(Vec::with_capacity(n * PUB_HISTORY_DIM))
        } else {
            None
        };
        let mut v20_global = if enc_v20 {
            Some(Vec::with_capacity(n * V20_GLOBAL_DIM))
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
            if let Some(ref mut vg) = v20_global {
                let mut row = [0.0f32; V20_GLOBAL_DIM];
                encode_v20_global(&s.state, data, &mut row);
                vg.extend_from_slice(&row);
            }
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
            pub_history,
            v20_global,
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
            let enc_v20 = self.cfg.enc_v20;
            let er = self.pool.install(|| {
                let items: Vec<(&GameState, &[ActionKey])> = self
                    .slots
                    .iter()
                    .map(|s| (&s.state, s.options.as_slice()))
                    .collect();
                encode_batch_packed_v20_into(
                    &items,
                    l_cfg,
                    enc_v20,
                    data,
                    learner_state_buf,
                    Some(learner_opt_buf),
                    None,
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
        let snap_ids = &self.opp_snap_ids;
        let l_cfg = self.learner_enc_cfg();
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let search_rgsc_buf = &mut self.search_rgsc_buf;
        let search_restarts = &mut self.search_rgsc_restarts;
        let search_map_counts = &mut self.search_rgsc_map_counts;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(actions[i] as usize, cfg, snap_ids, data))
                .collect();

            if cfg.rgsc_enabled() {
                finish_rgsc_resets_with_search(
                    slots,
                    cfg,
                    snap_ids,
                    rgsc_buf,
                    Some(search_rgsc_buf),
                    Some(search_restarts),
                    Some(search_map_counts),
                    rgsc_rng,
                    data,
                );
            }

            let any_opp = slots.iter().any(|s| s.active_policy() != 0);
            if any_opp {
                return (outcomes, None);
            }

            let items: Vec<(&GameState, &[ActionKey])> = slots
                .iter()
                .map(|s| (&s.state, s.options.as_slice()))
                .collect();
            let er = encode_batch_packed_v20_into(
                &items,
                l_cfg,
                cfg.enc_v20,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
                None,
            );
            (outcomes, Some(er))
        });

        self.refresh_partitions();
        let mut meta = self.assemble_step_meta(outcomes, data);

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
            let enc_v20 = self.cfg.enc_v20;
            let dual_res = self.pool.install(|| {
                let l_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_learner_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let lr = encode_batch_packed_v20_into(
                    &l_items,
                    l_cfg,
                    enc_v20,
                    data,
                    learner_state_buf,
                    Some(learner_opt_buf),
                    None,
                )?;
                let o_items: Vec<(&GameState, &[ActionKey])> = self
                    .cur_opp_slots
                    .iter()
                    .map(|&si| (&self.slots[si].state, self.slots[si].options.as_slice()))
                    .collect();
                let or = encode_batch_packed_v20_into(
                    &o_items,
                    o_cfg,
                    enc_v20,
                    data,
                    opp_state_buf,
                    Some(opp_opt_buf),
                    None,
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
        let snap_ids = &self.opp_snap_ids;
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let search_rgsc_buf = &mut self.search_rgsc_buf;
        let search_restarts = &mut self.search_rgsc_restarts;
        let search_map_counts = &mut self.search_rgsc_map_counts;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, new_l_slots, new_o_slots, enc_res) = self.pool.install(|| {
            let outcomes: Vec<SlotStepOutcome> = slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| slot.step_one(slot_actions[i], cfg, snap_ids, data))
                .collect();

            if cfg.rgsc_enabled() {
                finish_rgsc_resets_with_search(
                    slots,
                    cfg,
                    snap_ids,
                    rgsc_buf,
                    Some(search_rgsc_buf),
                    Some(search_restarts),
                    Some(search_map_counts),
                    rgsc_rng,
                    data,
                );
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
            // Group opponent slots contiguously by `(opp_id, slot_id)` for zero-copy per-group slicing.
            new_o.sort_unstable_by_key(|&si| (slots[si].active_policy(), si));

            let l_items: Vec<(&GameState, &[ActionKey])> = new_l
                .iter()
                .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                .collect();
            let l_res = encode_batch_packed_v20_into(
                &l_items,
                l_cfg,
                cfg.enc_v20,
                data,
                learner_state_buf,
                Some(learner_opt_buf),
                None,
            );

            let dual_res = match l_res {
                Ok(lr) => {
                    let o_items: Vec<(&GameState, &[ActionKey])> = new_o
                        .iter()
                        .map(|&si| (&slots[si].state, slots[si].options.as_slice()))
                        .collect();
                    encode_batch_packed_v20_into(
                        &o_items,
                        o_cfg,
                        cfg.enc_v20,
                        data,
                        opp_state_buf,
                        Some(opp_opt_buf),
                        None,
                    )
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
        let mut meta = self.assemble_step_meta(outcomes, data);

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

    fn assemble_step_meta(&self, outcomes: Vec<SlotStepOutcome>, data: &GameData) -> StepMeta {
        let collect_inc = self.cfg.collect_inc_aux;
        let collect_hist = self.cfg.collect_history;
        let enc_v20 = self.cfg.enc_v20;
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
        let mut next_v20_global = if enc_v20 {
            Some(Vec::with_capacity(n_l * V20_GLOBAL_DIM))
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
            if let Some(ref mut nvg) = next_v20_global {
                let mut row = [0.0f32; V20_GLOBAL_DIM];
                encode_v20_global(&s.state, data, &mut row);
                nvg.extend_from_slice(&row);
            }
            if let Some(ref mut nbcs) = next_boot_cur_stats {
                nbcs.extend_from_slice(&cur_stats_i16(&s.state));
            }
            if let Some(ref mut nbip) = next_boot_in_break_phase2 {
                nbip.push(u8::from(s.pre_break_money.is_some()));
            }
        }
        let n_o = self.cur_opp_slots.len();
        let mut next_opp_pub_history = if collect_hist {
            Some(Vec::with_capacity(n_o * PUB_HISTORY_DIM))
        } else {
            None
        };
        let mut next_opp_v20_global = if enc_v20 {
            Some(Vec::with_capacity(n_o * V20_GLOBAL_DIM))
        } else {
            None
        };
        if next_opp_pub_history.is_some() || next_opp_v20_global.is_some() {
            for &si in &self.cur_opp_slots {
                let s = &self.slots[si];
                if let Some(ref mut oph) = next_opp_pub_history {
                    let mut row = [0.0f32; PUB_HISTORY_DIM];
                    s.history
                        .encode_for_actor(engine::to_move(&s.state), &s.state, &mut row);
                    oph.extend_from_slice(&row);
                }
                if let Some(ref mut ovg) = next_opp_v20_global {
                    let mut row = [0.0f32; V20_GLOBAL_DIM];
                    encode_v20_global(&s.state, data, &mut row);
                    ovg.extend_from_slice(&row);
                }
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
            next_is_turn,
            next_crossed_opp_turn,
            next_episode_id,
            next_turn_number,
            next_is_rgsc_restart,
            next_pub_history,
            next_opp_pub_history,
            next_v20_global,
            next_opp_v20_global,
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

    /// Record the learner's scalar `V_world` predictions (actor perspective, length `n_l`) for the
    /// current tick BEFORE calling `step_and_encode_*_into`. Resolves pending deterministic steps
    /// from the prior tick with automatic cross-actor sign alignment (`v_aligned = -v_now` if actor
    /// flipped) and pushes pre-decision states with `priority = (v_aligned - v_prev)^2` into PRB.
    /// Zero-overhead no-op returning `0` when `rgsc_restart_prob == 0.0`.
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
            if let Some(pending) = slot.rgsc_pending.take() {
                if pending.episode_id == slot.episode_id
                    && v_now.is_finite()
                    && pending.v_prev.is_finite()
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

    /// Runtime adjustment of `rgsc_restart_prob` (clamped to `[0.0, 1.0]`).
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

    /// Return full `Turn-stratified TTL=1 RGSC` + Turn-0 T10 opening-health telemetry snapshot.
    pub fn rgsc_stats(&self) -> RgscStats {
        let mut det_skipped_rng = 0u64;
        let mut restarts = 0u64;
        let mut turn0_resets = 0u64;
        let mut restart_turn_sum = 0u64;
        let mut turn0_t10_games = 0u64;
        let mut turn0_t10_appeal_sum = 0i64;
        let mut turn0_t10_cons_sum = 0i64;
        for s in &self.slots {
            det_skipped_rng += s.rgsc_det_skipped_rng;
            restarts += s.rgsc_restarts;
            turn0_resets += s.turn0_resets;
            restart_turn_sum += s.rgsc_restart_turn_sum;
            turn0_t10_games += s.turn0_t10_games;
            turn0_t10_appeal_sum += s.turn0_t10_appeal_sum;
            turn0_t10_cons_sum += s.turn0_t10_cons_sum;
        }
        let mean_restart_turn = if restarts > 0 {
            (restart_turn_sum as f64) / (restarts as f64)
        } else {
            0.0
        };
        let denom_seats = (turn0_t10_games as f64) * 2.0;
        let turn0_t10_appeal_mean = if turn0_t10_games > 0 {
            (turn0_t10_appeal_sum as f64) / denom_seats
        } else {
            0.0
        };
        let turn0_t10_cons_mean = if turn0_t10_games > 0 {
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

    /// Read-only diagnostic snapshot of slot `slot_idx`'s current `GameState` as JSON string.
    pub fn slot_snapshot_json(&self, slot_idx: usize, data: &GameData) -> Result<String, PpoError> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            PpoError::InvalidState(format!(
                "slot_idx {slot_idx} out of range [0, {})",
                self.slots.len()
            ))
        })?;
        Ok(slot.state.to_snapshot_json(data).to_string())
    }

    /// Read-only diagnostic flag indicating whether `slot_idx` is currently playing an RGSC restart.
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
    // Search-State-Seeded 2D-RGSC API (`search_rgsc_buf`)
    // ------------------------------------------------------------------------

    /// Runtime adjustment of `search_rgsc_prob`, strictly capped at `[0.0, 0.50]` to guarantee
    /// `>= 50%` Turn-0 full-game coverage.
    pub fn set_search_rgsc_prob(&mut self, prob: f32) {
        self.cfg.search_rgsc_prob = if prob.is_finite() {
            prob.clamp(0.0, 0.50)
        } else {
            0.0
        };
    }

    /// Push a pre-built `RgscEntry` directly into `search_rgsc_buf` (untagged Rust fast path).
    pub fn push_search_rgsc_entry(&mut self, entry: RgscEntry) -> bool {
        if entry.state.over || !entry.priority.is_finite() || entry.priority < 0.0 {
            return false;
        }
        self.search_rgsc_buf.push(
            entry.priority,
            entry.turn,
            entry.state,
            entry.history,
            entry.knowledge,
            &mut self.rgsc_rng,
        )
    }

    /// Push a Search-RGSC snapshot with mandatory fail-closed `source_tag` guard (banning `v7_turbo`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_search_rgsc_state(
        &mut self,
        state: GameState,
        history: PublicHistoryTracker,
        knowledge: [PublicKnowledgeTracker; N_PLAYERS],
        priority: f32,
        source_tag: &str,
        target_turn: Option<u16>,
        data: &GameData,
    ) -> Result<bool, PpoError> {
        if is_forbidden_rgsc_source_tag(source_tag) {
            self.search_rgsc_source_rejected += 1;
            return Err(PpoError::InvalidState(format!(
                "forbidden Search-RGSC source_tag '{source_tag}': v7_turbo seeds are banned in Arkos 2.2"
            )));
        }
        if !priority.is_finite() || priority < 0.0 {
            return Err(PpoError::InvalidAction(format!(
                "search_rgsc priority must be finite and >= 0.0, got {priority}"
            )));
        }
        if state.over {
            return Ok(false);
        }
        let opts = engine::legal_options(&state, data);
        if opts.is_empty() {
            return Ok(false);
        }
        let actor = engine::to_move(&state);
        let turn = target_turn.unwrap_or(state.players[actor as usize].turns_taken);
        Ok(self.search_rgsc_buf.push(
            priority,
            turn,
            state,
            history,
            knowledge,
            &mut self.rgsc_rng,
        ))
    }

    /// Deterministically replay `(deal_seed, seat_maps, actions)` from Turn-0 while faithfully
    /// reconstructing `GameState`, `PublicHistoryTracker`, `PublicKnowledgeTracker`, and
    /// `hidden_reveal_epoch`, then ingest into `search_rgsc_buf` (with fail-closed `v7_turbo` reject).
    #[allow(clippy::too_many_arguments)]
    pub fn push_search_rgsc_from_replay(
        &mut self,
        deal_seed: u64,
        seat_maps: [MapId; N_PLAYERS],
        actions: &[usize],
        priority: f32,
        source_tag: &str,
        target_turn: Option<u16>,
        use_py_rng: bool,
        auto_advance_forced: bool,
        data: &GameData,
    ) -> Result<bool, PpoError> {
        if is_forbidden_rgsc_source_tag(source_tag) {
            self.search_rgsc_source_rejected += 1;
            return Err(PpoError::InvalidState(format!(
                "forbidden Search-RGSC source_tag '{source_tag}': v7_turbo seeds are banned in Arkos 2.2"
            )));
        }
        if !priority.is_finite() || priority < 0.0 {
            return Err(PpoError::InvalidAction(format!(
                "search_rgsc priority must be finite and >= 0.0, got {priority}"
            )));
        }
        let (mut state, init_evs) = public_events::capture_public_events_ret(|| {
            engine::new_game_with_seat_maps(deal_seed, seat_maps, data, use_py_rng)
        });
        let mut history = PublicHistoryTracker::new();
        let mut knowledge = fresh_knowledge();
        for tk in &mut knowledge {
            tk.observe_all(&init_evs);
        }
        if auto_advance_forced && !state.over {
            let actor0 = engine::to_move(&state);
            let (_tr, evs) = public_events::capture_public_events_ret(|| {
                advance_forced_tracked_with_history(&mut state, actor0, Some(&mut history), data)
            });
            for tk in &mut knowledge {
                tk.observe_all(&evs);
            }
        }
        for (step_idx, &act_idx) in actions.iter().enumerate() {
            if state.over {
                return Ok(false);
            }
            let opts = engine::legal_options(&state, data);
            if act_idx >= opts.len() {
                return Err(PpoError::InvalidAction(format!(
                    "replay step {step_idx}: action_idx {act_idx} out of range [0, {})",
                    opts.len()
                )));
            }
            let actor = engine::to_move(&state);
            let snap = PublicPreSnap::capture(&state, actor);
            let evs = public_events::capture_public_events(|| {
                engine::step_trusted(&mut state, &opts[act_idx], data);
            });
            history.record_public_action_snap(actor, &snap, &opts[act_idx], &state, data);
            for tk in &mut knowledge {
                tk.observe_all(&evs);
            }
            if auto_advance_forced && !state.over {
                let (_tr, fevs) = public_events::capture_public_events_ret(|| {
                    advance_forced_tracked_with_history(&mut state, actor, Some(&mut history), data)
                });
                for tk in &mut knowledge {
                    tk.observe_all(&fevs);
                }
            }
        }
        if state.over {
            return Ok(false);
        }
        // Always leave the stored Search-RGSC snapshot at a >=2-option decision point.
        let actor_end = engine::to_move(&state);
        let (tr_end, end_evs) = public_events::capture_public_events_ret(|| {
            advance_forced_tracked_with_history(&mut state, actor_end, Some(&mut history), data)
        });
        for tk in &mut knowledge {
            tk.observe_all(&end_evs);
        }
        if state.over || tr_end.options.is_empty() {
            return Ok(false);
        }
        let actor = engine::to_move(&state);
        let turn = target_turn.unwrap_or(state.players[actor as usize].turns_taken);
        Ok(self.search_rgsc_buf.push(
            priority,
            turn,
            state,
            history,
            knowledge,
            &mut self.rgsc_rng,
        ))
    }

    /// Return Search-State-Seeded 2D-RGSC telemetry snapshot.
    pub fn search_rgsc_stats(&self) -> SearchRgscStats {
        let mut turn0_resets = 0u64;
        for s in &self.slots {
            turn0_resets += s.turn0_resets;
        }
        SearchRgscStats {
            prob: self.cfg.search_rgsc_prob,
            min_turn: self.cfg.search_rgsc_min_turn,
            max_turn: self.cfg.search_rgsc_max_turn,
            max_buf: self.search_rgsc_buf.max_buf(),
            buf_len: self.search_rgsc_buf.len(),
            pushed: self.search_rgsc_buf.pushed(),
            popped: self.search_rgsc_buf.popped(),
            restarts: self.search_rgsc_restarts,
            turn0_resets,
            source_rejected: self.search_rgsc_source_rejected,
            map_counts: self.search_rgsc_map_counts,
        }
    }

    // ------------------------------------------------------------------------
    // Arkos 2.2 Native `enc_v21` + Three-Generation (`v18/v20/v21`) Rollout API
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

    /// Encode initial states with Learner in native `enc_v21` 3-slab format and every active
    /// opponent group strictly isolated into its assigned `encoder_version ∈ {18, 20, 21}`
    /// (`privileged = false` for ALL opponent groups).
    pub fn encode_initial_v21(
        &self,
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<V21InitialOutput, PpoError> {
        let priv_l = self.cfg.privileged;
        let opp_vers = &self.opp_encoder_versions;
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
                pack_len,
                data,
            );
            (lb, og)
        });

        let (n_o, m_o, opp_slices) = Self::build_v21_opp_group_slices(&opp_groups);
        let n_l = self.cur_learner_slots.len();
        let mut learner_slots = Vec::with_capacity(n_l);
        let mut actor = Vec::with_capacity(n_l);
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
        let opp_slots: Vec<i32> = self.cur_opp_slots.iter().map(|&si| si as i32).collect();
        let meta = InitialEncodeMeta {
            n_l: learner_batch.batch_size,
            m_l: learner_batch.total_options,
            pack_l: learner_batch.pack_len,
            n_o,
            m_o,
            pack_o: 1,
            learner_slots,
            opp_slots,
            opp_groups: opp_slices,
            actor,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            is_rgsc_restart,
            pub_history,
            opp_pub_history: None,
            v20_global: None,
            opp_v20_global: None,
            boot_cur_stats,
            boot_in_break_phase2,
        };
        Ok(V21InitialOutput {
            learner_batch,
            opp_groups,
            meta,
        })
    }

    /// Fused single-barrier `step + RGSC/Search-RGSC reset + native enc_v21 learner encode +
    /// isolated Three-Gen (v18/v20/v21) opponent encode`.
    pub fn step_and_encode_v21(
        &mut self,
        learner_actions: &[i32],
        opp_actions: &[i32],
        pack_len: Option<usize>,
        data: &GameData,
    ) -> Result<V21StepOutput, PpoError> {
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
        let snap_ids = &self.opp_snap_ids;
        let opp_vers = &self.opp_encoder_versions;
        let slots = &mut self.slots;
        let rgsc_buf = &mut self.rgsc_buf;
        let search_rgsc_buf = &mut self.search_rgsc_buf;
        let search_restarts = &mut self.search_rgsc_restarts;
        let search_map_counts = &mut self.search_rgsc_map_counts;
        let rgsc_rng = &mut self.rgsc_rng;

        let (outcomes, new_l_slots, new_o_slots, learner_batch, opp_groups) =
            self.pool.install(|| {
                let outcomes: Vec<SlotStepOutcome> = slots
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, slot)| slot.step_one(slot_actions[i], cfg, snap_ids, data))
                    .collect();

                if cfg.rgsc_enabled() {
                    finish_rgsc_resets_with_search(
                        slots,
                        cfg,
                        snap_ids,
                        rgsc_buf,
                        Some(search_rgsc_buf),
                        Some(search_restarts),
                        Some(search_map_counts),
                        rgsc_rng,
                        data,
                    );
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
                let og = encode_opp_groups_isolated(slots, &new_o, opp_vers, pack_len, data);
                (outcomes, new_l, new_o, lb, og)
            });

        self.cur_learner_slots = new_l_slots;
        self.cur_opp_slots = new_o_slots;
        let mut meta = self.assemble_step_meta(outcomes, data);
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

    /// Encode ALL `n_envs` slots state-only in native `enc_v21` 3-slab format (skipping options)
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

        let n = self.slots.len();
        let mut actor = Vec::with_capacity(n);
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
        let meta = BootstrapMeta {
            n_envs: batch.batch_size,
            pack_len: batch.pack_len,
            actor,
            is_turn,
            crossed_opp_turn,
            episode_id,
            turn_number,
            pub_history,
            v20_global: None,
            boot_cur_stats,
            boot_in_break_phase2,
        };
        Ok((batch, meta))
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
        for _ in 0..1000 {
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
    fn ppo_grouped_csr_opp_slices_snap_id_and_reset_slots() {
        let gd = game_data();
        let n = 32;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 909090,
            num_threads: 4,
            v18_housing: true,
            privileged: true,
            pool_fraction: 0.0,
            max_decisions: 2500,
            use_py_rng: false,
            map_pool: MapId::ALL_25.to_vec(),
            map_weights: MapId::family_balanced_weights(&MapId::ALL_25),
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        env.set_opp_snap_id(1, 7);
        env.set_opp_snap_id(2, 99);
        env.set_group_fractions(&[(1, 0.25), (2, 0.25)], true)
            .unwrap();

        let mut l_bufs = OwnedBufs::new(n, n * 96, true, true);
        let mut o_bufs = OwnedBufs::new(n, n * 96, true, false);
        let init = {
            let (mut lsb, mut lob) = l_bufs.as_parts();
            let (mut osb, mut oob) = o_bufs.as_parts();
            env.encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
                .unwrap()
        };
        assert_eq!(init.n_l + init.n_o, n);
        assert!(!init.opp_groups.is_empty());
        // Verify contiguous slices and exact group-local 0-based `owner`
        let mut prev_n_end = 0usize;
        let mut prev_m_end = 0usize;
        for g in &init.opp_groups {
            assert_eq!(g.n_start, prev_n_end);
            assert_eq!(g.m_start, prev_m_end);
            assert!(g.n_end > g.n_start);
            assert!(g.m_end > g.m_start);
            let n_g = (g.n_end - g.n_start) as i32;
            let mut m_chk = g.m_start;
            for local_i in 0..n_g {
                let cnt = o_bufs.counts[g.n_start + local_i as usize] as usize;
                for k in 0..cnt {
                    assert_eq!(o_bufs.owner[m_chk + k], local_i);
                }
                m_chk += cnt;
            }
            assert_eq!(m_chk, g.m_end);
            prev_n_end = g.n_end;
            prev_m_end = g.m_end;
        }
        assert_eq!(prev_n_end, init.n_o);
        assert_eq!(prev_m_end, init.m_o);

        // Step 10 ticks then reset half the slots cleanly
        let mut cur_n_l = init.n_l;
        let mut cur_n_o = init.n_o;
        for _ in 0..10 {
            let l_acts = vec![0i32; cur_n_l];
            let o_acts = vec![0i32; cur_n_o];
            let meta = {
                let (mut lsb, mut lob) = l_bufs.as_parts();
                let (mut osb, mut oob) = o_bufs.as_parts();
                env.step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap()
            };
            let mut p_n = 0usize;
            let mut p_m = 0usize;
            for g in &meta.opp_groups {
                assert_eq!(g.n_start, p_n);
                assert_eq!(g.m_start, p_m);
                let n_g = (g.n_end - g.n_start) as i32;
                for &ow in &o_bufs.owner[g.m_start..g.m_end] {
                    assert!(ow >= 0 && ow < n_g);
                }
                p_n = g.n_end;
                p_m = g.m_end;
            }
            assert_eq!(p_n, meta.n_o);
            assert_eq!(p_m, meta.m_o);
            cur_n_l = meta.n_l;
            cur_n_o = meta.n_o;
        }
        assert!(env.stats().total_decisions > 0);
        // Bump snap_id for group 1 and reset even slots
        env.set_opp_snap_id(1, 8);
        let even_slots: Vec<usize> = (0..n).step_by(2).collect();
        env.reset_slots(&even_slots, gd).unwrap();
        env.reset_stats();
        assert_eq!(env.stats().total_decisions, 0);
        assert_eq!(env.stats().total_games, 0);
        assert_eq!(env.stats().pending_audits, 0);
        for &si in &even_slots {
            assert_eq!(env.slots[si].game_decisions, 0);
            if let SlotMode::VsOpponent { opp_id: 1, opp_snap_id, .. } = env.slots[si].mode {
                assert_eq!(opp_snap_id, 8);
            }
        }

        // Verify `has_vs_opponent_slots()` stays true after deferred transition to empty groups
        assert!(env.has_vs_opponent_slots());
        env.set_group_fractions(&[], false).unwrap();
        assert!(env.has_vs_opponent_slots());
        env.set_group_fractions(&[], true).unwrap();
        assert!(!env.has_vs_opponent_slots());

        // Verify `set_slot_modes(..., immediate=true)` resolves opp_snap_id==0 from self.opp_snap_ids
        env.set_opp_snap_id(1, 77);
        let mut custom_modes = vec![SlotMode::SelfPlay; n];
        custom_modes[0] = SlotMode::VsOpponent {
            learner_seat: 0,
            opp_id: 1,
            opp_snap_id: 0,
        };
        env.set_slot_modes(&custom_modes, true).unwrap();
        assert!(env.has_vs_opponent_slots());
        assert_eq!(
            env.slots[0].mode,
            SlotMode::VsOpponent {
                learner_seat: 0,
                opp_id: 1,
                opp_snap_id: 77
            }
        );
    }

    #[test]
    fn ppo_asym_selfplay_excludes_tier_s_maps() {
        let pool = MapId::ALL_25.to_vec();
        let weights = MapId::family_balanced_weights(&pool);
        let cfg = PpoEnvConfig {
            base_seed: 20269999,
            map_pool: pool,
            map_weights: weights,
            asym_selfplay_prob: 1.0,
            asym_excluded_maps: vec![MapId::Map0, MapId::PlanA],
            ..Default::default()
        };
        let mut saw_map0 = 0usize;
        let mut saw_plana = 0usize;
        let mut saw_asym = 0usize;
        for slot in 0..256 {
            for seq in 1..=20u64 {
                let [m0, m1] = PpoSlot::pick_seat_maps(slot, seq, SlotMode::SelfPlay, &cfg);
                if m0 == MapId::Map0 {
                    assert_eq!(m1, MapId::Map0, "Map0 must stay 100% mirror!");
                    saw_map0 += 1;
                } else if m0 == MapId::PlanA {
                    assert_eq!(m1, MapId::PlanA, "PlanA must stay 100% mirror!");
                    saw_plana += 1;
                } else {
                    assert_ne!(m0, m1, "eligible non-excluded map must pair asymmetrically at p=1.0!");
                    assert_ne!(m1, MapId::Map0, "excluded Map0 must never be sampled as m1!");
                    assert_ne!(m1, MapId::PlanA, "excluded PlanA must never be sampled as m1!");
                    saw_asym += 1;
                }
            }
        }
        assert!(saw_map0 > 50 && saw_plana > 50 && saw_asym > 1000);
    }
    #[test]
    fn ppo_rgsc_disabled_bit_exact_and_zero_overhead() {
        let gd = game_data();
        let n = 4usize;
        let cfg_a = PpoEnvConfig {
            n_envs: n,
            base_seed: 20268801,
            num_threads: 2,
            max_decisions: 120,
            rgsc_restart_prob: 0.0,
            ..Default::default()
        };
        let cfg_b = cfg_a.clone();
        let mut env_a = PpoVecEnv::new(cfg_a, gd);
        let mut env_b = PpoVecEnv::new(cfg_b, gd);
        let mut ba = OwnedBufs::new(n, 4096, true, true);
        let mut bb = OwnedBufs::new(n, 4096, true, true);
        let (mut sba, mut oba) = ba.as_parts();
        let (mut sbb, mut obb) = bb.as_parts();
        let ma0 = env_a.encode_initial_into(&mut sba, &mut oba, None, gd).unwrap();
        let mb0 = env_b.encode_initial_into(&mut sbb, &mut obb, None, gd).unwrap();
        assert_eq!(ma0.is_rgsc_restart, vec![0u8; n]);
        assert_eq!(mb0.is_rgsc_restart, vec![0u8; n]);

        for step in 0..80 {
            let vw = vec![0.25f32; n];
            // Calling record_v_world on env_a while disabled must be a 0-push no-op
            assert_eq!(env_a.record_v_world(&vw).unwrap(), 0);
            let acts: Vec<i32> = (0..n)
                .map(|i| {
                    let c = ba.counts[i] as usize;
                    ((step * 7 + i * 3) % c) as i32
                })
                .collect();
            let (mut sba, mut oba) = ba.as_parts();
            let (mut sbb, mut obb) = bb.as_parts();
            let ma = env_a
                .step_and_encode_into(&acts, &mut sba, &mut oba, gd)
                .unwrap();
            let mb = env_b
                .step_and_encode_into(&acts, &mut sbb, &mut obb, gd)
                .unwrap();
            assert_eq!(ma.next_actor, mb.next_actor);
            assert_eq!(ma.next_episode_id, mb.next_episode_id);
            assert_eq!(ma.next_turn_number, mb.next_turn_number);
            assert_eq!(ma.next_is_rgsc_restart, vec![0u8; n]);
            assert_eq!(ba.scalars, bb.scalars);
            assert_eq!(ba.packed_card_ids, bb.packed_card_ids);
            assert_eq!(ba.option_words, bb.option_words);
        }
        let rs = env_a.rgsc_stats();
        assert!(!rs.enabled);
        assert_eq!(rs.prb_len, 0);
        assert_eq!(rs.pushed, 0);
        assert_eq!(rs.restarts, 0);
    }

    #[test]
    fn ppo_rgsc_cross_actor_sign_alignment_and_determinism_filter() {
        let gd = game_data();
        let cfg = PpoEnvConfig {
            n_envs: 2,
            base_seed: 20268802,
            num_threads: 1,
            max_decisions: 400,
            rgsc_restart_prob: 0.5,
            rgsc_min_turn: 1,
            rgsc_max_turn: 40,
            rgsc_max_buf: 64,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(2, 4096, true, true);
        let (mut sb, mut ob) = bufs.as_parts();
        env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();

        // Advance past ActionDraft/SetupKeep into mid-game turns while recording asymmetric v_world:
        // Seat 0 always gets +0.6, Seat 1 always gets -0.6 -> zero-sum CONSISTENT (aligned diff == 0)!
        for step in 0..80 {
            let vw: Vec<f32> = env
                .cur_learner_slots
                .iter()
                .map(|&si| {
                    if engine::to_move(&env.slots[si].state) == 0 {
                        0.6
                    } else {
                        -0.6
                    }
                })
                .collect();
            let _ = env.record_v_world(&vw).unwrap();
            let acts: Vec<i32> = (0..2)
                .map(|i| ((step + i) % (bufs.counts[i] as usize)) as i32)
                .collect();
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&acts, &mut sb, &mut ob, gd)
                .unwrap();
        }
        let st = env.rgsc_stats();
        assert!(st.enabled);
        assert!(
            st.pushed > 0,
            "expected deterministic steps to be pushed into PRB, got 0"
        );
        // Because v(seat0)=+0.6 and v(seat1)=-0.6 is zero-sum consistent across actor flips,
        // aligned TD drop MUST be exactly 0.0 (proving cross-actor sign flip works!).
        assert!(
            st.mean_prb_priority < 1e-6,
            "expected ~0.0 mean priority for zero-sum consistent V across actor flips, got {}",
            st.mean_prb_priority
        );

        // Now pass constant +0.6 for BOTH seats -> cross-actor transitions have (-0.6 - 0.6)^2 = 1.44!
        let mut env2 = PpoVecEnv::new(
            PpoEnvConfig {
                n_envs: 2,
                base_seed: 20268802,
                num_threads: 1,
                max_decisions: 400,
                rgsc_restart_prob: 0.5,
                rgsc_min_turn: 1,
                rgsc_max_turn: 40,
                rgsc_max_buf: 64,
                ..Default::default()
            },
            gd,
        );
        let mut b2 = OwnedBufs::new(2, 4096, true, true);
        let (mut sb2, mut ob2) = b2.as_parts();
        env2.encode_initial_into(&mut sb2, &mut ob2, None, gd).unwrap();
        for step in 0..80 {
            let _ = env2.record_v_world(&[0.6, 0.6]).unwrap();
            let acts: Vec<i32> = (0..2)
                .map(|i| ((step + i) % (b2.counts[i] as usize)) as i32)
                .collect();
            let (mut sb2, mut ob2) = b2.as_parts();
            env2.step_and_encode_into(&acts, &mut sb2, &mut ob2, gd)
                .unwrap();
        }
        let st2 = env2.rgsc_stats();
        assert!(
            st2.mean_prb_priority > 0.05,
            "expected >0 priority when constant +0.6 disagrees across actor flip, got {}",
            st2.mean_prb_priority
        );
    }

    #[test]
    fn ppo_rgsc_restart_ttl1_redeterminizes_hidden_preserves_public() {
        let gd = game_data();
        let n = 4usize;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20268803,
            num_threads: 2,
            max_decisions: 55,
            rgsc_restart_prob: 1.0,
            rgsc_min_turn: 1,
            rgsc_max_turn: 40,
            rgsc_max_buf: 128,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, 8192, true, true);
        let (mut sb, mut ob) = bufs.as_parts();
        env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();

        let mut saw_rgsc_meta = false;
        let mut saw_snapshot_valid = false;
        for step in 0..140 {
            let vw: Vec<f32> = (0..n)
                .map(|i| (((step + i * 5) % 11) as f32 - 5.0) * 0.15)
                .collect();
            let _ = env.record_v_world(&vw).unwrap();
            let acts: Vec<i32> = (0..n)
                .map(|i| ((step * 3 + i) % (bufs.counts[i] as usize)) as i32)
                .collect();
            let (mut sb, mut ob) = bufs.as_parts();
            let meta = env.step_and_encode_into(&acts, &mut sb, &mut ob, gd).unwrap();
            for i in 0..n {
                if meta.next_is_rgsc_restart[i] == 1 {
                    saw_rgsc_meta = true;
                    assert!(env.slot_is_rgsc_restart(i).unwrap());
                    assert!(
                        meta.next_turn_number[i] >= 1,
                        "RGSC restart must begin at mid-game turn >= 1"
                    );
                    let snap = env.slot_snapshot_json(i, gd).unwrap();
                    assert!(snap.contains("\"players\"") && snap.contains("\"display\""));
                    saw_snapshot_valid = true;
                }
            }
        }
        assert!(saw_rgsc_meta, "expected at least one RGSC restart");
        assert!(saw_snapshot_valid);
        let st = env.rgsc_stats();
        assert!(st.restarts > 0);
        assert_eq!(
            st.popped, st.restarts,
            "strict TTL=1: every restart must correspond to a permanently popped PRB entry"
        );
        let stats = env.stats();
        assert_eq!(
            st.restarts + st.turn0_resets,
            stats.total_games,
            "restarts + turn0_resets must equal total_games"
        );

        let audits = env.drain_completed_audits();
        assert!(!audits.is_empty());
        assert!(
            audits.iter().any(|a| a.is_rgsc_restart && a.rgsc_start_turn >= 1),
            "expected completed RGSC restart game in drain_completed_audits"
        );
    }

    #[test]
    fn ppo_rgsc_dual_vs_opponent_and_turn0_t10_health() {
        let gd = game_data();
        let n = 6usize;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20268804,
            num_threads: 2,
            pool_fraction: 0.5,
            max_decisions: 120,
            rgsc_restart_prob: 0.5,
            rgsc_min_turn: 2,
            rgsc_max_turn: 40,
            rgsc_max_buf: 128,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut lbuf = OwnedBufs::new(n, 8192, true, true);
        let mut obuf = OwnedBufs::new(n, 8192, true, false);
        let (mut lsb, mut lob) = lbuf.as_parts();
        let (mut osb, mut oob) = obuf.as_parts();
        let m0 = env
            .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
            .unwrap();
        let mut n_l = m0.n_l;
        let mut n_o = m0.n_o;

        for step in 0..320 {
            let vw: Vec<f32> = (0..n_l)
                .map(|i| (((step + i * 3) % 7) as f32 - 3.0) * 0.2)
                .collect();
            let _ = env.record_v_world(&vw).unwrap();
            let l_acts: Vec<i32> = (0..n_l)
                .map(|i| ((step + i) % (lbuf.counts[i] as usize)) as i32)
                .collect();
            let o_acts: Vec<i32> = (0..n_o)
                .map(|i| ((step * 2 + i) % (obuf.counts[i] as usize)) as i32)
                .collect();
            let (mut lsb, mut lob) = lbuf.as_parts();
            let (mut osb, mut oob) = obuf.as_parts();
            let m = env
                .step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap();
            assert_eq!(m.next_is_rgsc_restart.len(), m.n_l);
            n_l = m.n_l;
            n_o = m.n_o;
        }
        let st = env.rgsc_stats();
        assert!(st.pushed > 0);
        assert!(st.restarts > 0);
        assert!(
            st.turn0_t10_games > 0,
            "expected Turn-0 games reaching >=10 turns to record T10 opening health"
        );
        assert_eq!(st.restarts + st.turn0_resets, env.stats().total_games);
    }

    #[test]
    fn ppo_rgsc_overflow_retry_idempotent() {
        let gd = game_data();
        let n = 4usize;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20268805,
            num_threads: 1,
            max_decisions: 40,
            rgsc_restart_prob: 1.0,
            rgsc_min_turn: 1,
            rgsc_max_turn: 40,
            rgsc_max_buf: 64,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut big = OwnedBufs::new(n, 8192, true, true);
        let (mut sb, mut ob) = big.as_parts();
        env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();

        // Populate PRB and approach truncation boundary
        for step in 0..38 {
            let vw = vec![(step % 3) as f32 * 0.3; n];
            let _ = env.record_v_world(&vw).unwrap();
            let acts: Vec<i32> = (0..n)
                .map(|i| ((step + i) % (big.counts[i] as usize)) as i32)
                .collect();
            let (mut sb, mut ob) = big.as_parts();
            env.step_and_encode_into(&acts, &mut sb, &mut ob, gd)
                .unwrap();
        }
        // Trigger BufferTooSmall right across truncation/RGSC reset, then retry with big buffer
        let mut tiny = OwnedBufs::new(n, 2, true, true);
        let acts = vec![0i32; n];
        let mut saw_overflow = false;
        for _ in 0..5 {
            let vw = vec![0.4f32; n];
            let _ = env.record_v_world(&vw).unwrap();
            let (mut tsb, mut tob) = tiny.as_parts();
            let err = env.step_and_encode_into(&acts, &mut tsb, &mut tob, gd);
            if matches!(err, Err(PpoError::BufferTooSmall(_))) {
                saw_overflow = true;
                let popped_before = env.rgsc_stats().popped;
                let games_before = env.stats().total_games;
                let (mut bsb, mut bob) = big.as_parts();
                let meta = env
                    .step_and_encode_into(&acts, &mut bsb, &mut bob, gd)
                    .unwrap();
                assert_eq!(meta.next_is_rgsc_restart.len(), n);
                // Retry must NOT double-step or double-pop PRB!
                assert_eq!(env.rgsc_stats().popped, popped_before);
                assert_eq!(env.stats().total_games, games_before);
                break;
            }
        }
        assert!(saw_overflow, "expected tiny option buffer to trigger BufferTooSmall");
    }
    #[test]
    fn ppo_rgsc_restart_whitebox_public_preserved_hidden_scrambled_and_ttl1() {
        let gd = game_data();
        let cfg = PpoEnvConfig {
            n_envs: 1,
            base_seed: 20268806,
            num_threads: 1,
            max_decisions: 40,
            rgsc_restart_prob: 1.0,
            rgsc_min_turn: 1,
            rgsc_max_turn: 40,
            rgsc_max_buf: 1, // capacity=1 so we know the exact sole entry about to be popped!
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(1, 4096, true, true);
        let (mut sb, mut ob) = bufs.as_parts();
        env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();

        // Advance 39 decisions (1 step away from max_decisions=40 truncation)
        for step in 0..39 {
            let vw = [(step % 5) as f32 * 0.25];
            let _ = env.record_v_world(&vw).unwrap();
            let a = (step % (bufs.counts[0] as usize)) as i32;
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&[a], &mut sb, &mut ob, gd).unwrap();
        }
        assert_eq!(env.rgsc_buf.len(), 1, "PRB capacity=1 must hold 1 captured entry");
        // Snapshot the exact pre-decision state currently sitting in the PRB
        let mut probe_rng = GameRng::fast(999);
        let entry = env.rgsc_buf.pop_prioritized(&mut probe_rng).unwrap();
        let pre_state = entry.state.clone();
        let pre_actor = engine::to_move(&pre_state) as usize;
        let pre_opp = 1 - pre_actor;
        let pre_knowledge = entry.knowledge.clone();
        // Re-insert the exact same entry into a fresh capacity=1 buffer
        env.rgsc_buf = RgscBuffer::new(1);
        assert!(env.rgsc_buf.push(
            entry.priority,
            entry.turn,
            entry.state,
            entry.history,
            entry.knowledge,
            &mut probe_rng
        ));
        assert_eq!(env.rgsc_buf.len(), 1);

        // Decision #40 triggers truncation -> finish_rgsc_resets pops entry (TTL=1) & constrained_determinize_v2!
        let _ = env.record_v_world(&[0.5]).unwrap();
        let (mut sb, mut ob) = bufs.as_parts();
        let meta = env.step_and_encode_into(&[0], &mut sb, &mut ob, gd).unwrap();
        assert_eq!(meta.truncated[0], 1);
        assert_eq!(meta.next_is_rgsc_restart[0], 1);
        assert!(env.rgsc_buf.is_empty(), "strict TTL=1 must empty the 1-entry PRB");

        let post = &env.slots[0].state;
        // Public zones & actor's own private hand/final cards MUST be 100% preserved
        assert_eq!(post.display, pre_state.display);
        assert_eq!(post.players[0].appeal, pre_state.players[0].appeal);
        assert_eq!(post.players[1].appeal, pre_state.players[1].appeal);
        assert_eq!(post.players[0].conservation, pre_state.players[0].conservation);
        assert_eq!(post.players[1].conservation, pre_state.players[1].conservation);
        assert_eq!(post.players[pre_actor].hand, pre_state.players[pre_actor].hand);
        assert_eq!(
            post.players[pre_actor].final_cards,
            pre_state.players[pre_actor].final_cards
        );
        // RT-64: every known opponent public hand card from PublicKnowledgeTracker MUST stay in opp's hand!
        for &known_c in &pre_knowledge[pre_actor].opps[pre_opp].certain_hand {
            assert!(
                post.players[pre_opp].hand.contains(&known_c),
                "RT-64: constrained_determinize_v2 dropped known opp hand card {known_c:?}"
            );
        }
        // Hidden deck & RNG MUST be re-determinized (never leaking real future draws!)
        assert_ne!(post.rng, pre_state.rng, "RGSC restart must reseed GameRng!");
        assert_ne!(post.deck, pre_state.deck, "RGSC restart must shuffle hidden deck!");
    }
    #[test]
    fn ppo_rgsc_per_player_turn_window_12_30_and_per_seat_t10() {
        let gd = game_data();
        let n = 2usize;
        // Default 12..=30 per-player turns (= ~24..61 total turns)
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20268807,
            num_threads: 1,
            max_decisions: 350,
            rgsc_restart_prob: 1.0,
            rgsc_min_turn: 12,
            rgsc_max_turn: 30,
            rgsc_max_buf: 512,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut bufs = OwnedBufs::new(n, 8192, true, true);
        let (mut sb, mut ob) = bufs.as_parts();
        env.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();

        let mut saw_total_ge_14_but_actor_lt_12 = false;
        let mut saw_total_ge_12_but_seat_lt_10 = false;
        let mut saw_late_push_total_ge_40 = false;
        let mut prev_pushed = 0u64;

        for step in 0..420 {
            let vw: Vec<f32> = (0..n)
                .map(|i| (((step + i * 3) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let _ = env.record_v_world(&vw).unwrap();

            // Check invariants BEFORE stepping when still on initial Turn-0 games
            let st_now = env.rgsc_stats();
            let max_seat_turn = env
                .slots
                .iter()
                .map(|s| s.state.players[0].turns_taken.max(s.state.players[1].turns_taken))
                .max()
                .unwrap_or(0);
            let max_total_turn = env
                .slots
                .iter()
                .map(|s| total_turn_number(&s.state))
                .max()
                .unwrap_or(0);

            if st_now.restarts == 0 && max_seat_turn < 12 && max_total_turn >= 14 {
                saw_total_ge_14_but_actor_lt_12 = true;
                assert_eq!(
                    st_now.pushed, 0,
                    "MUST NOT push when per-player turns_taken < 12 even if total_turns={max_total_turn} >= 14!"
                );
            }
            if st_now.restarts == 0 && max_seat_turn < 10 && max_total_turn >= 12 {
                saw_total_ge_12_but_seat_lt_10 = true;
                assert_eq!(
                    st_now.turn0_t10_games, 0,
                    "Turn-0 T10 MUST NOT trigger before per-seat turns_taken >= 10 (total_turns={max_total_turn})!"
                );
            }
            if st_now.restarts == 0 && st_now.pushed > prev_pushed {
                let any_late = env.slots.iter().any(|s| {
                    let a = engine::to_move(&s.state) as usize;
                    let tot = total_turn_number(&s.state);
                    s.state.players[a].turns_taken >= 20 && tot >= 40
                });
                if any_late {
                    saw_late_push_total_ge_40 = true;
                }
            }
            prev_pushed = st_now.pushed;

            let acts: Vec<i32> = (0..n)
                .map(|i| ((step * 3 + i) % (bufs.counts[i] as usize)) as i32)
                .collect();
            let (mut sb, mut ob) = bufs.as_parts();
            env.step_and_encode_into(&acts, &mut sb, &mut ob, gd)
                .unwrap();
        }

        assert!(
            saw_total_ge_14_but_actor_lt_12,
            "test should have exercised total_turns >= 14 while per-player turns_taken < 12"
        );
        assert!(
            saw_total_ge_12_but_seat_lt_10,
            "test should have exercised total_turns >= 12 while per-seat turns_taken < 10"
        );
        assert!(
            saw_late_push_total_ge_40,
            "Turn-stratified TTL=1 RGSC 12..=30 MUST capture late-game states with per-player turns_taken >= 20 (total_turns >= 40)!"
        );
        let st = env.rgsc_stats();
        assert!(st.turn0_t10_games >= 2, "both Turn-0 games should cross per-seat T10");
        assert!(st.restarts >= 1, "expected at least one RGSC restart");
        assert!(
            st.mean_restart_turn >= 12.0 && st.mean_restart_turn <= 30.0,
            "mean_restart_turn ({}) must be inside per-player window [12, 30]",
            st.mean_restart_turn
        );
    }
    #[test]
    fn ppo_collect_history_and_opp_next_turn_targets_alignment() {
        let gd = game_data();
        // 1. Unit test exact compute_opp_next_turn_targets edge cases:
        //    - Multi-frame turn shares next opp Turn action
        //    - XToken (-2) masks to -1 (never skips ahead 2 turns!)
        //    - Done / episode boundary prevents cross-episode bleed
        //    - VsOpponent OppTurnEvent (opp_turn_after) propagates across learner sub-steps & game-ending opp turn!
        let slots = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
        let eps = [10u64, 10, 10, 10, 10, 10, 20, 11, 11, 11, 11];
        let actors = [0u8, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0];
        let dones = [0u8, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0];
        let truncs = [0u8; 11];
        // Slot 0 (SelfPlay):
        //   t=0 (seat0 Turn Build=1), t=1 (seat0 sub=-1) -> next seat1 Turn is t=2 (Animals=0)
        //   t=2 (seat1 Turn Animals=0), t=3 (seat1 sub=-1) -> next seat0 Turn is t=4 (Cards=2)
        //   t=4 (seat0 Turn Cards=2) -> next seat1 Turn is t=5 (XToken=-2) => target MUST be -1!
        //   t=5 (seat1 XToken=-2, done=1) -> target MUST be -1 (no bleed from ep=20 at t=6!)
        //   t=6 (ep=20, seat0 Turn Sponsors=4) -> rollout ends => -1
        // Slot 1 (VsOpponent, learner=seat0):
        //   t=7 (seat0 Turn Build=1), t=8 (seat0 sub=-1), t=9 (seat0 sub=-1, opp ended game with Turn Assoc=3 via opp_turn_after=3 & done=1!)
        //   t=10 (seat0 next ep or post-done=-1)
        let sta = [1i8, -1, 0, -1, 2, -2, 4, 1, -1, -1, -1];
        let ota = [-1i8, -1, -1, -1, -1, -1, -1, -1, -1, 3, -1];
        let tgt = compute_opp_next_turn_targets(&slots, &eps, &actors, &dones, &truncs, &sta, &ota);
        assert_eq!(tgt, vec![0, 0, 2, 2, -1, -1, -1, 3, 3, 3, -1]);

        // 2. Live PpoVecEnv(collect_history=true, pool_fraction=0.5) E2E check
        let n = 4usize;
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20266201,
            num_threads: 2,
            pool_fraction: 0.5,
            max_decisions: 120,
            collect_history: true,
            ..Default::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut lbuf = OwnedBufs::new(n, 8192, true, true);
        let mut obuf = OwnedBufs::new(n, 8192, true, false);
        let (mut lsb, mut lob) = lbuf.as_parts();
        let (mut osb, mut oob) = obuf.as_parts();
        let m0 = env
            .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
            .unwrap();
        let ph0 = m0.pub_history.as_ref().expect("initial pub_history present");
        assert_eq!(ph0.len(), m0.n_l * PUB_HISTORY_DIM);
        assert!(ph0.iter().all(|&x| x == 0.0));

        let mut all_slots = Vec::new();
        let mut all_eps = Vec::new();
        let mut all_actors = Vec::new();
        let mut all_dones = Vec::new();
        let mut all_truncs = Vec::new();
        let mut all_sta = Vec::new();
        let mut all_ota = Vec::new();
        let mut last_idx = vec![-1isize; n];
        let mut last_ep = vec![0u64; n];
        let mut saw_nonzero_hist = false;
        let mut saw_opp_turn_event = false;
        let mut n_l = m0.n_l;
        let mut n_o = m0.n_o;

        for step in 0..160 {
            let l_acts: Vec<i32> = (0..n_l)
                .map(|i| ((step + i) % (lbuf.counts[i] as usize)) as i32)
                .collect();
            let o_acts: Vec<i32> = (0..n_o)
                .map(|i| ((step * 3 + i) % (obuf.counts[i] as usize)) as i32)
                .collect();
            let (mut lsb, mut lob) = lbuf.as_parts();
            let (mut osb, mut oob) = obuf.as_parts();
            let m = env
                .step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap();
            let sph = m.step_pub_history.as_ref().unwrap();
            let sta = m.step_turn_action.as_ref().unwrap();
            let sfot = m.step_forced_opp_turn.as_ref().unwrap();
            assert_eq!(sph.len(), m.prev_slots.len() * PUB_HISTORY_DIM);
            assert!(sph.iter().all(|x| x.is_finite()));
            if sph.iter().any(|&x| x != 0.0) {
                saw_nonzero_hist = true;
            }
            for i in 0..m.prev_slots.len() {
                let idx = all_slots.len();
                let sl = m.prev_slots[i] as usize;
                all_slots.push(m.prev_slots[i]);
                all_eps.push(m.prev_episode_id[i]);
                all_actors.push(m.prev_actor[i]);
                all_dones.push(m.done[i]);
                all_truncs.push(m.truncated[i]);
                all_sta.push(sta[i]);
                all_ota.push(sfot[i]);
                if m.done[i] != 0 || m.truncated[i] != 0 {
                    last_idx[sl] = -1;
                } else {
                    last_idx[sl] = idx as isize;
                    last_ep[sl] = m.prev_episode_id[i];
                }
            }
            for ev in &m.opp_turn_events {
                saw_opp_turn_event = true;
                let sl = ev.slot_id as usize;
                if last_idx[sl] >= 0 && last_ep[sl] == ev.episode_id {
                    let k = last_idx[sl] as usize;
                    if all_ota[k] == -1 {
                        all_ota[k] = ev.action_kind;
                    }
                }
            }
            for dt in &m.delayed_terminals {
                let sl = dt.slot_id as usize;
                if last_idx[sl] >= 0 && last_ep[sl] == dt.episode_id {
                    let k = last_idx[sl] as usize;
                    if dt.truncated != 0 {
                        all_truncs[k] = 1;
                    } else {
                        all_dones[k] = 1;
                    }
                    last_idx[sl] = -1;
                }
            }
            n_l = m.n_l;
            n_o = m.n_o;
        }
        assert!(saw_nonzero_hist, "collect_history must populate non-zero public history features");
        assert!(saw_opp_turn_event, "VsOpponent slots must emit opp_turn_events");
        let tgts = compute_opp_next_turn_targets(
            &all_slots, &all_eps, &all_actors, &all_dones, &all_truncs, &all_sta, &all_ota,
        );
        let valid_cnt = tgts.iter().filter(|&&x| (0..=4).contains(&x)).count();
        assert!(valid_cnt > 40, "expected >40 valid opp_next_turn_action targets, got {valid_cnt}");
        assert!(tgts.iter().all(|&x| (-1..=4).contains(&x)));
    }

    #[test]
    fn ppo_rgsc_selfplay_only_never_restarts_vs_opponent_slots() {
        let gd = game_data();
        let n = 6usize;
        // (a) Default rgsc_selfplay_only = true: 3 SelfPlay + 3 VsOpponent slots
        let cfg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20269901,
            num_threads: 2,
            pool_fraction: 0.5,
            max_decisions: 120,
            rgsc_restart_prob: 0.8,
            rgsc_min_turn: 2,
            rgsc_max_turn: 40,
            rgsc_max_buf: 128,
            rgsc_selfplay_only: true,
            ..Default::default()
        };
        assert!(PpoEnvConfig::default().rgsc_selfplay_only);
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut lbuf = OwnedBufs::new(n, 8192, true, true);
        let mut obuf = OwnedBufs::new(n, 8192, true, false);
        let (mut lsb, mut lob) = lbuf.as_parts();
        let (mut osb, mut oob) = obuf.as_parts();
        let m0 = env
            .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
            .unwrap();
        let mut n_l = m0.n_l;
        let mut n_o = m0.n_o;
        for step in 0..320 {
            let vw: Vec<f32> = (0..n_l)
                .map(|i| (((step + i * 3) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let _ = env.record_v_world(&vw).unwrap();
            let l_acts: Vec<i32> = (0..n_l)
                .map(|i| ((step + i) % (lbuf.counts[i] as usize)) as i32)
                .collect();
            let o_acts: Vec<i32> = (0..n_o)
                .map(|i| ((step * 2 + i) % (obuf.counts[i] as usize)) as i32)
                .collect();
            let (mut lsb, mut lob) = lbuf.as_parts();
            let (mut osb, mut oob) = obuf.as_parts();
            let m = env
                .step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap();
            // Never flag a VsOpponent slot as RGSC restart
            for (&sl, &flag) in m.learner_slots.iter().zip(m.next_is_rgsc_restart.iter()) {
                if !matches!(env.slots[sl as usize].mode, SlotMode::SelfPlay) {
                    assert_eq!(flag, 0, "VsOpponent slot {sl} leaked into RGSC restart!");
                }
            }
            n_l = m.n_l;
            n_o = m.n_o;
        }
        let audits = env.drain_completed_audits();
        let sp_rgsc = audits.iter().filter(|a| a.is_selfplay && a.is_rgsc_restart).count();
        let vs_total = audits.iter().filter(|a| !a.is_selfplay).count();
        let vs_rgsc = audits.iter().filter(|a| !a.is_selfplay && a.is_rgsc_restart).count();
        assert!(sp_rgsc > 0, "SelfPlay slots must still get RGSC restarts");
        assert!(vs_total > 0, "expected completed VsOpponent games");
        assert_eq!(vs_rgsc, 0, "rgsc_selfplay_only=true must produce ZERO VsOpponent RGSC restarts");

        // (b) Explicit rgsc_selfplay_only = false still allows legacy behavior if toggled
        let cfg_leg = PpoEnvConfig {
            n_envs: n,
            base_seed: 20269901,
            num_threads: 2,
            pool_fraction: 0.5,
            max_decisions: 120,
            rgsc_restart_prob: 0.95,
            rgsc_min_turn: 2,
            rgsc_max_turn: 40,
            rgsc_max_buf: 128,
            rgsc_selfplay_only: false,
            ..Default::default()
        };
        let mut env_leg = PpoVecEnv::new(cfg_leg, gd);
        let (mut lsb, mut lob) = lbuf.as_parts();
        let (mut osb, mut oob) = obuf.as_parts();
        let m0 = env_leg
            .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
            .unwrap();
        let mut n_l = m0.n_l;
        let mut n_o = m0.n_o;
        for step in 0..320 {
            let vw: Vec<f32> = (0..n_l)
                .map(|i| (((step + i * 3) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let _ = env_leg.record_v_world(&vw).unwrap();
            let l_acts: Vec<i32> = (0..n_l)
                .map(|i| ((step + i) % (lbuf.counts[i] as usize)) as i32)
                .collect();
            let o_acts: Vec<i32> = (0..n_o)
                .map(|i| ((step * 2 + i) % (obuf.counts[i] as usize)) as i32)
                .collect();
            let (mut lsb, mut lob) = lbuf.as_parts();
            let (mut osb, mut oob) = obuf.as_parts();
            let m = env_leg
                .step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
                .unwrap();
            n_l = m.n_l;
            n_o = m.n_o;
        }
        let audits_leg = env_leg.drain_completed_audits();
        let vs_rgsc_leg = audits_leg.iter().filter(|a| !a.is_selfplay && a.is_rgsc_restart).count();
        assert!(vs_rgsc_leg > 0, "rgsc_selfplay_only=false toggle should reproduce legacy VsOpponent restarts");
    }

    #[test]
    fn ppo_vec_env_enc_v20_and_collect_history_dual_e2e() {
        let gd = game_data();
        let n = 4usize;

        // Helper for v20 staging buffers
        let make_v20_bufs = |privileged: bool| -> OwnedBufs {
            OwnedBufs {
                scalars: vec![0.0; n * V::TOTAL_SCALARS_2P],
                context: vec![0; n * 2],
                packed_card_ids: vec![0; n * V::N_SET_SLOTS_2P],
                packed_set_extras: vec![0.0; n * V::N_SET_SLOTS_2P * V::SET_EXTRA_V20],
                packed_slot_kind: vec![0; n * V::N_SET_SLOTS_2P],
                maps_dyn: vec![0; n * 2 * V::N_CELLS * V::MAP_DYN_V20],
                maps_bid: vec![0; n * 2],
                priv_sets: vec![0; n * V::PRIV_SLOTS],
                priv_positions: vec![0.0; n * V::PRIV_SLOTS],
                priv_scalars: vec![0.0; n * V::PRIV_SCALARS],
                option_words: vec![0; 8192 * 3],
                option_cards: vec![0; 8192 * 5],
                option_numbers: vec![0.0; 8192 * V::OPT_NUMBERS_V20],
                option_cell_ids: vec![0; 8192 * V::MAX_OPTION_CELLS],
                option_packed_slots: vec![0; 8192 * 5],
                option_build_cat: vec![0; 8192],
                counts: vec![0; n],
                owner: vec![0; 8192],
                privileged,
            }
        };

        // 1. Compare enc_v20=true vs enc_v20=false on identical seed & actions
        let cfg_v20 = PpoEnvConfig {
            n_envs: n,
            base_seed: 20269920,
            num_threads: 2,
            pool_fraction: 0.5,
            max_decisions: 120,
            collect_history: true,
            enc_v20: true,
            ..Default::default()
        };
        let cfg_v18 = PpoEnvConfig {
            enc_v20: false,
            ..cfg_v20.clone()
        };
        let mut env20 = PpoVecEnv::new(cfg_v20, gd);
        let mut env18 = PpoVecEnv::new(cfg_v18, gd);

        let mut lbuf20 = make_v20_bufs(true);
        let mut obuf20 = make_v20_bufs(false);
        let mut lbuf18 = OwnedBufs::new(n, 8192, true, true);
        let mut obuf18 = OwnedBufs::new(n, 8192, true, false);

        let m0_20 = {
            let (mut lsb, mut lob) = lbuf20.as_parts();
            let (mut osb, mut oob) = obuf20.as_parts();
            env20
                .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
                .unwrap()
        };
        let m0_18 = {
            let (mut lsb, mut lob) = lbuf18.as_parts();
            let (mut osb, mut oob) = obuf18.as_parts();
            env18
                .encode_initial_into(&mut lsb, &mut lob, Some((&mut osb, &mut oob)), gd)
                .unwrap()
        };
        assert!(m0_18.v20_global.is_none());
        assert!(m0_18.opp_v20_global.is_none());
        assert_eq!(m0_20.v20_global.as_ref().unwrap().len(), m0_20.n_l * V::V20_GLOBAL_DIM);
        assert_eq!(m0_20.opp_v20_global.as_ref().unwrap().len(), m0_20.n_o * V::V20_GLOBAL_DIM);
        assert_eq!(m0_20.pub_history.as_ref().unwrap().len(), m0_20.n_l * PUB_HISTORY_DIM);
        assert_eq!(m0_20.opp_pub_history.as_ref().unwrap().len(), m0_20.n_o * PUB_HISTORY_DIM);
        // Scalars are 100% bit-identical!
        assert_eq!(
            &lbuf20.scalars[..m0_20.n_l * V::TOTAL_SCALARS_2P],
            &lbuf18.scalars[..m0_18.n_l * V::TOTAL_SCALARS_2P]
        );

        let mut n_l = m0_20.n_l;
        let mut n_o = m0_20.n_o;
        let mut saw_nonzero_v20_global = false;
        let mut saw_nonzero_opp_hist = false;
        for step in 0..100 {
            let l_acts: Vec<i32> = (0..n_l)
                .map(|i| ((step + i) % (lbuf20.counts[i] as usize)) as i32)
                .collect();
            let o_acts: Vec<i32> = (0..n_o)
                .map(|i| ((step * 3 + i) % (obuf20.counts[i] as usize)) as i32)
                .collect();
            let m20 = {
                let (mut lsb, mut lob) = lbuf20.as_parts();
                let (mut osb, mut oob) = obuf20.as_parts();
                env20
                    .step_and_encode_dual_into(
                        &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                    )
                    .unwrap()
            };
            let m18 = {
                let (mut lsb, mut lob) = lbuf18.as_parts();
                let (mut osb, mut oob) = obuf18.as_parts();
                env18
                    .step_and_encode_dual_into(
                        &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                    )
                    .unwrap()
            };
            assert!(m18.next_v20_global.is_none());
            assert!(m18.next_opp_v20_global.is_none());
            let nvg = m20.next_v20_global.as_ref().unwrap();
            let ovg = m20.next_opp_v20_global.as_ref().unwrap();
            let oph = m20.next_opp_pub_history.as_ref().unwrap();
            assert_eq!(nvg.len(), m20.n_l * V::V20_GLOBAL_DIM);
            assert_eq!(ovg.len(), m20.n_o * V::V20_GLOBAL_DIM);
            assert_eq!(oph.len(), m20.n_o * PUB_HISTORY_DIM);
            assert!(nvg.iter().all(|x| x.is_finite()));
            assert!(ovg.iter().all(|x| x.is_finite()));
            if nvg.iter().any(|&x| x != 0.0) {
                saw_nonzero_v20_global = true;
            }
            if oph.iter().any(|&x| x != 0.0) {
                saw_nonzero_opp_hist = true;
            }
            // Scalars remain bit-identical across every single step!
            assert_eq!(
                &lbuf20.scalars[..m20.n_l * V::TOTAL_SCALARS_2P],
                &lbuf18.scalars[..m18.n_l * V::TOTAL_SCALARS_2P]
            );
            n_l = m20.n_l;
            n_o = m20.n_o;
        }
        assert!(saw_nonzero_v20_global);
        assert!(saw_nonzero_opp_hist);

        // Bootstrap check
        let bm20 = {
            let (mut lsb, _) = lbuf20.as_parts();
            env20.encode_all_for_bootstrap_into(&mut lsb, gd).unwrap()
        };
        let bm18 = {
            let (mut lsb, _) = lbuf18.as_parts();
            env18.encode_all_for_bootstrap_into(&mut lsb, gd).unwrap()
        };
        assert!(bm18.v20_global.is_none());
        assert_eq!(bm20.v20_global.as_ref().unwrap().len(), n * V::V20_GLOBAL_DIM);
        assert_eq!(bm20.pub_history.as_ref().unwrap().len(), n * PUB_HISTORY_DIM);
        assert_eq!(bm18.pub_history.as_ref().unwrap().len(), n * PUB_HISTORY_DIM);
    }

    #[test]
    fn rgsc_restart_preserves_public_history_no_amnesia() {
        let gd = game_data();
        let cfg = PpoEnvConfig {
            n_envs: 8,
            base_seed: 20269951,
            num_threads: 2,
            privileged: true,
            v18_housing: true,
            enc_v20: true,
            collect_history: true,
            max_decisions: 60,
            rgsc_restart_prob: 1.0,
            rgsc_min_turn: 2,
            rgsc_max_turn: 30,
            rgsc_max_buf: 64,
            ..PpoEnvConfig::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        let mut v_rng = GameRng::fast(12345);
        // Step envs for 60 ticks while submitting alternating v_world so PRB fills with non-empty histories
        let mut saw_rgsc_restart = false;
        let mut checked_non_amnesia = false;
        for step_i in 0..220usize {
            let n_l = env.cur_learner_slots.len();
            if n_l > 0 {
                let v_vals: Vec<f32> = (0..n_l)
                    .map(|j| if (step_i + j) % 2 == 0 { 0.8 } else { -0.8 })
                    .collect();
                let _ = env.record_v_world(&v_vals);
            }
            let l_acts: Vec<usize> = env
                .cur_learner_slots
                .iter()
                .map(|&si| {
                    let n_o = env.slots[si].options.len().max(1);
                    v_rng.randrange(n_o)
                })
                .collect();
            // Step all learner slots directly
            let mut needs_reset = false;
            for (&si, &ai) in env.cur_learner_slots.iter().zip(l_acts.iter()) {
                let out = env.slots[si].step_one(ai, &env.cfg, &env.opp_snap_ids, gd);
                if env.slots[si].needs_rgsc_reset {
                    needs_reset = true;
                }
                let _ = out;
            }
            if needs_reset {
                finish_rgsc_resets(
                    &mut env.slots,
                    &env.cfg,
                    &env.opp_snap_ids,
                    &mut env.rgsc_buf,
                    &mut env.rgsc_rng,
                    gd,
                );
                for sl in &env.slots {
                    if sl.is_rgsc_restart && sl.game_decisions == 0 && !sl.state.over {
                        saw_rgsc_restart = true;
                        let actor = engine::to_move(&sl.state);
                        let mut h = [0.0f32; PUB_HISTORY_DIM];
                        sl.history.encode_for_actor(actor, &sl.state, &mut h);
                        // History summary features (any non-zero action/turn history) MUST NOT be wiped!
                        let non_turn_sum: f32 = h[..13].iter().chain(h[15..].iter()).map(|x| x.abs()).sum();
                        if sl.rgsc_start_turn >= 2 {
                            assert!(
                                non_turn_sum > 0.0,
                                "RGSC restart at turn {} wiped PublicHistoryTracker to all-zero amnesia!",
                                sl.rgsc_start_turn
                            );
                            checked_non_amnesia = true;
                        }
                    }
                }
            }
            env.refresh_partitions();
            if checked_non_amnesia {
                break;
            }
        }
        assert!(saw_rgsc_restart && checked_non_amnesia, "Expected at least one midgame RGSC restart with non-zero preserved PublicHistoryTracker");
    }

    #[test]
    fn rt62_simultaneous_order_randomization_covers_both_seats_equally() {
        let gd = game_data();
        let n_envs = 128usize;
        let cfg = PpoEnvConfig {
            n_envs,
            base_seed: 20269962,
            num_threads: 2,
            privileged: false,
            v18_housing: true,
            randomize_simultaneous_order: true,
            ..PpoEnvConfig::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        // On fresh ActionDraft Round 1, both Seat 0 and Seat 1 MUST act first ~50/50 with opp submitted == false!
        let mut draft_r1_seat1_first = 0usize;
        for sl in &env.slots {
            assert!(matches!(sl.state.stack.last(), Some(Frame::ActionDraft { .. })));
            let actor = engine::to_move(&sl.state);
            let ad = sl.state.action_draft.as_ref().unwrap();
            assert!(!ad.submitted[0] && !ad.submitted[1]);
            if actor == 1 {
                draft_r1_seat1_first += 1;
            }
        }
        assert!(
            (40..=88).contains(&draft_r1_seat1_first),
            "RT-62 ActionDraft R1 seat-1-first count should be ~64/128, got {draft_r1_seat1_first}"
        );
        // Step through 6 ActionDraft decisions (3 rounds x 2 seats) to reach SetupKeep
        for _ in 0..6 {
            for sl in &mut env.slots {
                let _ = sl.step_one(0, &env.cfg, &env.opp_snap_ids, gd);
            }
        }
        let mut setup_seat1_first = 0usize;
        for sl in &env.slots {
            assert!(matches!(sl.state.stack.last(), Some(Frame::SetupKeep { .. })));
            let actor = engine::to_move(&sl.state);
            // Both hands still have 8 cards because neither player has committed SetupKeep yet!
            assert_eq!(sl.state.players[0].hand.len(), 8);
            assert_eq!(sl.state.players[1].hand.len(), 8);
            if actor == 1 {
                setup_seat1_first += 1;
            }
        }
        assert!(
            (40..=88).contains(&setup_seat1_first),
            "RT-62 SetupKeep seat-1-first count should be ~64/128, got {setup_seat1_first}"
        );
    }

    #[test]
    fn rt64_rgsc_constrained_determinize_v2_zero_known_card_conflict() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(20269964, MapId::Map0, gd, false);
        let mut hist = PublicHistoryTracker::new();
        let mut know = fresh_knowledge();
        // Complete draft & setup cleanly while tracking knowledge
        for _ in 0..8 {
            let opts = engine::legal_options(&st, gd);
            let actor = engine::to_move(&st);
            let snap = PublicPreSnap::capture(&st, actor);
            let (_, evs) = public_events::capture_public_events_ret(|| {
                engine::step_trusted(&mut st, &opts[0], gd);
            });
            hist.record_public_action_snap(actor, &snap, &opts[0], &st, gd);
            for tk in &mut know {
                tk.observe_all(&evs);
            }
        }
        // Inject a publicly observed card into opponent (seat 1) hand + a known discarded final card for seat 0
        let actor = engine::to_move(&st);
        let opp = 1 - (actor as usize);
        let known_opp_card = st.players[opp].hand[0];
        if !st.players[opp].public_hand.contains(&known_opp_card) {
            st.players[opp].public_hand.push(known_opp_card);
        }
        know[actor as usize].observe(&PublicEvent::PublicToHand {
            player: opp as u8,
            card: known_opp_card,
        });
        let self_disc_final = st.final_deck.pop().expect("final_deck non-empty");
        st.final_discard.push(self_disc_final);
        know[actor as usize].observe(&PublicEvent::FinalDiscardToPile {
            player: actor,
            cards: vec![self_disc_final],
        });

        let mut buf = RgscBuffer::new_stratified(4, 0, 30);
        let mut rng = GameRng::fast(6401);
        assert!(buf.push(1.0, 15, st.clone(), hist, know, &mut rng));
        let cfg = PpoEnvConfig {
            n_envs: 1,
            base_seed: 20269965,
            num_threads: 1,
            rgsc_restart_prob: 1.0,
            collect_history: true,
            ..PpoEnvConfig::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        env.slots[0].needs_rgsc_reset = true;
        finish_rgsc_resets(
            &mut env.slots,
            &env.cfg,
            &env.opp_snap_ids,
            &mut buf,
            &mut rng,
            gd,
        );
        let det = &env.slots[0].state;
        assert!(env.slots[0].is_rgsc_restart);
        assert!(
            det.players[opp].hand.contains(&known_opp_card),
            "RT-64: known public opponent card MUST be preserved after RGSC constrained_determinize_v2"
        );
        assert!(
            !det.players[opp].final_cards.contains(&self_disc_final),
            "RT-64: actor's own discarded final card MUST NOT appear in opp final_cards after RGSC restart"
        );
    }

    #[test]
    fn ppo_search_rgsc_zero_prob_bit_identity_and_v7_reject() {
        let gd = game_data();
        // 1. Reverse test: search_rgsc_prob == 0.0 -> 0.00e+00 bit-identity vs baseline PpoVecEnv.
        let cfg_base = PpoEnvConfig {
            n_envs: 4,
            base_seed: 20351100,
            num_threads: 1,
            rgsc_restart_prob: 0.2,
            search_rgsc_prob: 0.0,
            collect_history: true,
            ..PpoEnvConfig::default()
        };
        let mut env_a = PpoVecEnv::new(cfg_base.clone(), gd);
        let mut env_b = PpoVecEnv::new(cfg_base, gd);
        let mut bufs_a = OwnedBufs::new(4, 4 * 96, true, true);
        let mut bufs_b = OwnedBufs::new(4, 4 * 96, true, true);
        {
            let (mut sa, mut oa) = bufs_a.as_parts();
            let (mut sb, mut ob) = bufs_b.as_parts();
            let ma = env_a.encode_initial_into(&mut sa, &mut oa, None, gd).unwrap();
            let mb = env_b.encode_initial_into(&mut sb, &mut ob, None, gd).unwrap();
            assert_eq!(ma.episode_id, mb.episode_id);
            assert_eq!(bufs_a.scalars, bufs_b.scalars);
        }
        let acts = vec![0i32; 4];
        for _ in 0..8 {
            let (mut sa, mut oa) = bufs_a.as_parts();
            let (mut sb, mut ob) = bufs_b.as_parts();
            let ma = env_a.step_and_encode_into(&acts, &mut sa, &mut oa, gd).unwrap();
            let mb = env_b.step_and_encode_into(&acts, &mut sb, &mut ob, gd).unwrap();
            assert_eq!(ma.next_episode_id, mb.next_episode_id);
            assert_eq!(bufs_a.scalars, bufs_b.scalars);
        }

        // 2. Forward test: fail-closed v7_turbo reject + 0.50 cap + replay ingestion + epoch preserve.
        let cfg_s = PpoEnvConfig {
            n_envs: 2,
            base_seed: 20351105,
            num_threads: 1,
            enc_v21: true,
            search_rgsc_prob: 0.85, // must clamp to 0.50
            search_rgsc_min_turn: 0,
            search_rgsc_max_turn: 28,
            search_rgsc_max_buf: 16,
            ..PpoEnvConfig::default()
        };
        let mut senv = PpoVecEnv::new(cfg_s, gd);
        assert!(
            (senv.search_rgsc_stats().prob - 0.50).abs() < 1e-6,
            "search_rgsc_prob must clamp to 0.50"
        );
        senv.set_search_rgsc_prob(0.99);
        assert!((senv.search_rgsc_stats().prob - 0.50).abs() < 1e-6);
        assert!(senv.config().collect_history, "enc_v21 must force collect_history=true");

        let rej = senv.push_search_rgsc_from_replay(
            20351109,
            [MapId::Map0, MapId::Map0],
            &[0, 0, 0],
            1.0,
            "v7_turbo_fast",
            None,
            false,
            false,
            gd,
        );
        assert!(rej.is_err(), "v7_turbo source_tag MUST fail-closed");
        assert_eq!(senv.search_rgsc_stats().source_rejected, 1);

        let ok = senv
            .push_search_rgsc_from_replay(
                20351109,
                [MapId::PlanA, MapId::PlanA],
                &[0, 0, 0, 0, 0],
                2.5,
                "v8_macro_fast",
                Some(12),
                false,
                false,
                gd,
            )
            .unwrap();
        assert!(ok, "clean v8_macro_fast replay must ingest into search_rgsc_buf");
        assert_eq!(senv.search_rgsc_stats().buf_len, 1);
    }

    #[test]
    fn ppo_three_gen_opponent_isolation_v21_v20_v18() {
        let gd = game_data();
        let cfg = PpoEnvConfig {
            n_envs: 8,
            base_seed: 20351200,
            num_threads: 2,
            enc_v21: true,
            privileged: true,
            ..PpoEnvConfig::default()
        };
        let mut env = PpoVecEnv::new(cfg, gd);
        // Fail-closed validation checks
        assert!(env.set_opp_encoder_version(0, 18).is_err());
        assert!(env.set_opp_encoder_version(1, 19).is_err());
        env.set_opp_encoder_version(1, 18).unwrap();
        env.set_opp_encoder_version(2, 20).unwrap();
        env.set_opp_encoder_version(3, 21).unwrap();
        assert_eq!(env.opp_encoder_version(1), 18);
        assert_eq!(env.opp_encoder_version(2), 20);
        assert_eq!(env.opp_encoder_version(3), 21);

        let modes = vec![
            SlotMode::SelfPlay,
            SlotMode::SelfPlay,
            SlotMode::VsOpponent { learner_seat: 0, opp_id: 1, opp_snap_id: 1 },
            SlotMode::VsOpponent { learner_seat: 1, opp_id: 1, opp_snap_id: 1 },
            SlotMode::VsOpponent { learner_seat: 0, opp_id: 2, opp_snap_id: 2 },
            SlotMode::VsOpponent { learner_seat: 1, opp_id: 2, opp_snap_id: 2 },
            SlotMode::VsOpponent { learner_seat: 0, opp_id: 3, opp_snap_id: 3 },
            SlotMode::VsOpponent { learner_seat: 1, opp_id: 3, opp_snap_id: 3 },
        ];
        env.set_slot_modes(&modes, true).unwrap();

        let init = env.encode_initial_v21(None, gd).unwrap();
        assert!(init.learner_batch.privileged);
        assert_eq!(init.learner_batch.batch_size, env.num_learner_slots());
        for g in &init.opp_groups {
            match (&g.batch, g.opp_id) {
                (OppGroupBatch::V18(b), 1) => {
                    assert_eq!(g.encoder_version, 18);
                    assert!(!b.config.privileged);
                }
                (OppGroupBatch::V20 { batch, pub_history }, 2) => {
                    assert_eq!(g.encoder_version, 20);
                    assert!(!batch.base.config.privileged);
                    assert_eq!(pub_history.len(), g.n_states * PUB_HISTORY_DIM);
                }
                (OppGroupBatch::V21(b), 3) => {
                    assert_eq!(g.encoder_version, 21);
                    assert!(!b.privileged);
                }
                other => panic!("unexpected opp group routing: opp_id={} ver={}", g.opp_id, other.1),
            }
        }
        let l_acts = vec![0i32; env.num_learner_slots()];
        let o_acts = vec![0i32; env.num_opp_slots()];
        let st = env.step_and_encode_v21(&l_acts, &o_acts, None, gd).unwrap();
        assert_eq!(st.learner_batch.batch_size, env.num_learner_slots());
        let (boot_b, boot_m) = env.encode_all_for_bootstrap_v21(None, gd).unwrap();
        assert_eq!(boot_b.batch_size, 8);
        assert_eq!(boot_b.total_options, 0);
        assert_eq!(boot_m.n_envs, 8);
    }
}
