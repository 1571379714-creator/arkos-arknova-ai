//! Search-State-Seeded 2D-RGSC Seeder & Clean-Source Guardrails (`Arkos 2.2` Step 0B).
//!
//! Design guarantees (V2.1 Pivoted Plan & `RT-62 / RT-64 / RT-70`):
//! 1. **Zero `v7_turbo` Contamination (Fail-Closed)**: Strictly validates every source tag AND
//!    search-config fingerprint (`race_eps == 0`, `sub_horizon_turns == 0`, `top_two_racing == false`,
//!    `cand_cum_prob == 0`, `min_cand_prob < 0.0079`) before admitting any snapshot. Only clean
//!    `pcr_a0`, `v43_fast`, `v43_titan`, and `v8_macro_*` trajectories are accepted.
//! 2. **Exact Turn-0 Replay Reconstruction**: Reconstructs `T10..=T28` snapshots by replaying exact
//!    `(deal_seed, seat_maps, actions)` through `arknova_core::engine` under
//!    `public_events::capture_public_events_ret`, preserving 100% exact `GameState`,
//!    `PublicHistoryTracker`, `[PublicKnowledgeTracker; N_PLAYERS]`, and `hidden_reveal_epoch`!
//! 3. **25-Map Uniform Stratified Pool (`<= 1.05x` skew) & Turn-0 Protection (`75–80%`)**:
//!    Uses `RgscBuffer::new_stratified(max_buf, 10, 28)` (`4 turn strata x 25 maps`, round-robin
//!    `map_cursor`, strict `TTL = 1`) and hard-caps `search_rgsc_prob <= 0.35` (recommended
//!    `0.20..=0.25`) so `>= 75–80%` of episodes start from Turn 0.
//! 4. **Causal Re-Determinization (`constrained_determinize_v2`)**: On every restart pop,
//!    re-determinizes hidden zones from the acting seat's `PublicKnowledgeTracker` (zero Zone-2 /
//!    Zone-5 known-card conflicts), clears the non-acting seat's private `self_discarded_final_*`,
//!    preserves `hidden_reveal_epoch`, and advances forced 1-option frames with full tracker updates.
//! 5. **Zero-Regression Opt-In**: When `search_rgsc_prob == 0.0`, `should_restart` returns `false`
//!    without consuming `rng` (exact `0.00e+00` bit-identity with baseline 2D-RGSC).

use crate::rgsc_buffer::{rng_uniform_f32, RgscBuffer, RgscEntry, RGSC_NUM_MAPS};
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{MapId, N_PLAYERS};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap};
use arknova_core::rng::GameRng;
use arknova_core::state::GameState;

/// Default lower turn bound (inclusive, acting player's `turns_taken`) for Search-RGSC snapshots.
pub const SEARCH_RGSC_DEFAULT_MIN_TURN: u16 = 10;

/// Default upper turn bound (inclusive, acting player's `turns_taken`) for Search-RGSC snapshots.
pub const SEARCH_RGSC_DEFAULT_MAX_TURN: u16 = 28;

/// Hard upper bound on `search_rgsc_prob` protecting Turn-0 full-game coverage (recommended `0.20..=0.25`).
pub const SEARCH_RGSC_MAX_PROB: f32 = 0.35;

/// Whitelisted clean search source prefixes accepted into the Search-RGSC seed pool.
pub const ALLOWED_CLEAN_SEARCH_SOURCES: &[&str] = &[
    "pcr_a0",
    "v43_fast",
    "v43_titan",
    "v8_macro_fast",
    "v8_macro_online_med",
    "v8_macro_online_high",
    "v8_macro_titan",
];

/// Forbidden substrings (case-insensitive) that trigger immediate fail-closed rejection.
const FORBIDDEN_SOURCE_TOKENS: &[&str] = &[
    "v7_turbo",
    "v7turbo",
    "turbo",
    "step5",
    "funnel",
    "screen_only",
];

/// Metadata & search-config fingerprint attached to every Search-RGSC trajectory snapshot.
#[derive(Clone, Debug)]
pub struct SearchRgscSourceMeta {
    pub source_tag: String,
    pub race_eps: f32,
    pub sub_horizon_turns: u8,
    pub top_two_racing: bool,
    pub cand_cum_prob: f32,
    pub min_cand_prob: f32,
}

impl SearchRgscSourceMeta {
    /// Construct a verified clean metadata record for an approved search source tag.
    pub fn clean(source_tag: impl Into<String>) -> Self {
        Self {
            source_tag: source_tag.into(),
            race_eps: 0.0,
            sub_horizon_turns: 0,
            top_two_racing: false,
            cand_cum_prob: 0.0,
            min_cand_prob: 0.005,
        }
    }
}

/// Fail-closed validation rejecting any `v7_turbo` source tag OR heuristic magic-constant fingerprint.
pub fn validate_clean_search_source(meta: &SearchRgscSourceMeta) -> Result<(), String> {
    let tag_trim = meta.source_tag.trim();
    if tag_trim.is_empty() {
        return Err("Search-RGSC rejected empty source_tag (fail-closed)".to_string());
    }
    let lower = tag_trim.to_ascii_lowercase();
    for bad in FORBIDDEN_SOURCE_TOKENS {
        if lower.contains(bad) {
            return Err(format!(
                "Search-RGSC HARD REJECT: forbidden v7_turbo/heuristic token '{bad}' in source_tag='{tag_trim}'"
            ));
        }
    }
    let allowed = ALLOWED_CLEAN_SEARCH_SOURCES
        .iter()
        .any(|&ok| lower == ok || lower.starts_with(&format!("{ok}_")) || lower.starts_with(&format!("{ok}:")));
    if !allowed {
        return Err(format!(
            "Search-RGSC HARD REJECT: unrecognized source_tag='{tag_trim}' (allowed: {:?})",
            ALLOWED_CLEAN_SEARCH_SOURCES
        ));
    }
    if !meta.race_eps.is_finite() || meta.race_eps > 0.0 {
        return Err(format!(
            "Search-RGSC HARD REJECT: non-zero raw race_eps={} (v7_turbo heuristic banned)",
            meta.race_eps
        ));
    }
    if meta.sub_horizon_turns > 0 {
        return Err(format!(
            "Search-RGSC HARD REJECT: sub_horizon_turns={} > 0 (v7_turbo sub_H=7 heuristic banned)",
            meta.sub_horizon_turns
        ));
    }
    if meta.top_two_racing {
        return Err("Search-RGSC HARD REJECT: top_two_racing=true (v7_turbo heuristic banned)".to_string());
    }
    if !meta.cand_cum_prob.is_finite() || meta.cand_cum_prob > 0.0 {
        return Err(format!(
            "Search-RGSC HARD REJECT: cand_cum_prob={} > 0 (v7_turbo heuristic banned)",
            meta.cand_cum_prob
        ));
    }
    if !meta.min_cand_prob.is_finite() || meta.min_cand_prob >= 0.0079 {
        return Err(format!(
            "Search-RGSC HARD REJECT: min_cand_prob={} >= 0.0079 (v7_turbo 0.008 pruning banned)",
            meta.min_cand_prob
        ));
    }
    Ok(())
}

/// Compact, bit-exact replayable trajectory specification for a `T10..=T28` Search-RGSC snapshot.
#[derive(Clone, Debug)]
pub struct SearchTrajectorySeed {
    pub deal_seed: u64,
    pub map_id: MapId,
    pub seat_maps: Option<[MapId; N_PLAYERS]>,
    pub actions: Vec<u16>,
    pub priority: f32,
    pub source_meta: SearchRgscSourceMeta,
}

/// Cumulative telemetry for `SearchRgscSeedBuffer`.
#[derive(Clone, Debug)]
pub struct SearchRgscStats {
    pub prob: f32,
    pub min_turn: u16,
    pub max_turn: u16,
    pub buf_len: usize,
    pub ingested: u64,
    pub rejected_v7_turbo: u64,
    pub restarts: u64,
    pub turn0_resets: u64,
    pub map_pop_counts: [u64; RGSC_NUM_MAPS],
}

/// Advance any single-option forced frames while keeping `PublicHistoryTracker` & `hidden_reveal_epoch` exact.
fn advance_forced_with_trackers(
    state: &mut GameState,
    mut history: Option<&mut PublicHistoryTracker>,
    knowledge: &mut [PublicKnowledgeTracker; N_PLAYERS],
    data: &GameData,
) {
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.len() != 1 {
            break;
        }
        let actor = engine::to_move(state);
        let opt = &opts[0];
        let snap = if history.is_some() {
            Some(PublicPreSnap::capture(state, actor))
        } else {
            None
        };
        let evs = public_events::capture_public_events(|| {
            engine::step_trusted(state, opt, data);
        });
        if let (Some(ref mut hist), Some(ref sp)) = (&mut history, &snap) {
            hist.record_public_action_snap(actor, sp, opt, state, data);
        }
        for tk in knowledge.iter_mut() {
            tk.observe_all(&evs);
        }
    }
}

/// Replay `(deal_seed, seat_maps, actions)` from Turn 0 to reconstruct an exact `RgscEntry` with
/// synchronized `GameState`, `PublicHistoryTracker`, `[PublicKnowledgeTracker; N_PLAYERS]`,
/// and `hidden_reveal_epoch`.
pub fn reconstruct_rgsc_entry_from_seed(
    seed: &SearchTrajectorySeed,
    min_turn: u16,
    max_turn: u16,
    data: &GameData,
) -> Result<RgscEntry, String> {
    validate_clean_search_source(&seed.source_meta)?;
    if !seed.priority.is_finite() || seed.priority <= 0.0 {
        return Err(format!(
            "Search-RGSC invalid priority={} (must be finite and > 0)",
            seed.priority
        ));
    }
    let seat_maps = seed.seat_maps.unwrap_or([seed.map_id, seed.map_id]);
    let mut state = engine::new_game_with_seat_maps(seed.deal_seed, seat_maps, data, false);
    let mut history = PublicHistoryTracker::new();
    let mut knowledge = [
        PublicKnowledgeTracker::new_for_players(0, N_PLAYERS as u8),
        PublicKnowledgeTracker::new_for_players(1, N_PLAYERS as u8),
    ];

    for (step_idx, &act_idx) in seed.actions.iter().enumerate() {
        if state.over {
            return Err(format!(
                "Search-RGSC replay terminated early at step {step_idx}/{}",
                seed.actions.len()
            ));
        }
        let actor = engine::to_move(&state);
        let opts = engine::legal_options(&state, data);
        let idx = act_idx as usize;
        if idx >= opts.len() {
            return Err(format!(
                "Search-RGSC replay invalid action idx={idx} >= n_opts={} at step {step_idx}",
                opts.len()
            ));
        }
        let opt = &opts[idx];
        let snap = PublicPreSnap::capture(&state, actor);
        let evs = public_events::capture_public_events(|| {
            engine::step_trusted(&mut state, opt, data);
        });
        history.record_public_action_snap(actor, &snap, opt, &state, data);
        for tk in &mut knowledge {
            tk.observe_all(&evs);
        }
    }

    advance_forced_with_trackers(&mut state, Some(&mut history), &mut knowledge, data);

    if state.over {
        return Err("Search-RGSC snapshot ended in a terminal state".to_string());
    }
    let opts_final = engine::legal_options(&state, data);
    if opts_final.is_empty() {
        return Err("Search-RGSC snapshot has zero legal options".to_string());
    }
    let actor = (engine::to_move(&state) as usize).min(N_PLAYERS - 1);
    let turn = state.players[actor].turns_taken;
    if turn < min_turn || turn > max_turn {
        return Err(format!(
            "Search-RGSC snapshot turn={turn} outside required window [{min_turn}..={max_turn}]"
        ));
    }

    Ok(RgscEntry {
        priority: seed.priority,
        turn,
        state,
        history,
        knowledge,
    })
}

/// Re-determinize a popped Search-RGSC `RgscEntry` causally via `constrained_determinize_v2`:
/// - Re-samples hidden zones strictly consistent with acting seat's `PublicKnowledgeTracker`
///   (ZERO Zone-2/Zone-5 known-card conflicts);
/// - Clears non-acting seat's private `self_discarded_final_{bottom,pile}` deductions;
/// - Preserves exact `hidden_reveal_epoch` & `PublicHistoryTracker`;
/// - Advances any forced 1-option frames while keeping both trackers synchronized.
pub fn prepare_search_rgsc_restart(
    entry: RgscEntry,
    collect_history: bool,
    rng: &mut GameRng,
    data: &GameData,
) -> (GameState, PublicHistoryTracker, [PublicKnowledgeTracker; N_PLAYERS]) {
    let actor = engine::to_move(&entry.state);
    let actor_idx = (actor as usize).min(N_PLAYERS - 1);
    let other_idx = 1 - actor_idx;
    let mut entry_knowledge = entry.knowledge;
    let mut det_state = determinize::constrained_determinize_v2(
        &entry.state,
        actor,
        &entry_knowledge[actor_idx],
        rng,
        data,
    );
    // Preserve exact monotonic hidden_reveal_epoch across causal re-determinization
    det_state.hidden_reveal_epoch = entry.state.hidden_reveal_epoch;
    // Non-acting seat's private final-discard deductions were invalidated by actor-view determinization
    entry_knowledge[other_idx].self_discarded_final_bottom.clear();
    entry_knowledge[other_idx].self_discarded_final_pile.clear();

    let mut entry_hist = entry.history;
    advance_forced_with_trackers(
        &mut det_state,
        if collect_history {
            Some(&mut entry_hist)
        } else {
            None
        },
        &mut entry_knowledge,
        data,
    );
    (det_state, entry_hist, entry_knowledge)
}

/// Dedicated 25-map uniform stratified `TTL = 1` Search-RGSC seed buffer (`T10..=T28`).
pub struct SearchRgscSeedBuffer {
    buf: RgscBuffer,
    prob: f32,
    min_turn: u16,
    max_turn: u16,
    ingested: u64,
    rejected_v7_turbo: u64,
    restarts: u64,
    turn0_resets: u64,
    map_pop_counts: [u64; RGSC_NUM_MAPS],
}

impl SearchRgscSeedBuffer {
    pub fn new(max_buf: usize, min_turn: u16, max_turn: u16, prob: f32) -> Result<Self, String> {
        if !prob.is_finite() || prob < 0.0 || prob > SEARCH_RGSC_MAX_PROB {
            return Err(format!(
                "search_rgsc_prob={prob} out of safe range [0.0, {SEARCH_RGSC_MAX_PROB}] (protects >=65-80% Turn-0 full games)"
            ));
        }
        let eff_max = max_turn.max(min_turn);
        Ok(Self {
            buf: RgscBuffer::new_stratified(max_buf.max(1), min_turn, eff_max),
            prob,
            min_turn,
            max_turn: eff_max,
            ingested: 0,
            rejected_v7_turbo: 0,
            restarts: 0,
            turn0_resets: 0,
            map_pop_counts: [0u64; RGSC_NUM_MAPS],
        })
    }

    #[inline]
    pub fn prob(&self) -> f32 {
        self.prob
    }

    pub fn set_prob(&mut self, prob: f32) -> Result<(), String> {
        if !prob.is_finite() || prob < 0.0 || prob > SEARCH_RGSC_MAX_PROB {
            return Err(format!(
                "search_rgsc_prob={prob} out of safe range [0.0, {SEARCH_RGSC_MAX_PROB}]"
            ));
        }
        self.prob = prob;
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Validate source metadata, reconstruct exact Turn-0 replay state+trackers, and push into 2D pool.
    pub fn push_seed(
        &mut self,
        seed: &SearchTrajectorySeed,
        rng: &mut GameRng,
        data: &GameData,
    ) -> Result<bool, String> {
        if let Err(e) = validate_clean_search_source(&seed.source_meta) {
            self.rejected_v7_turbo += 1;
            return Err(e);
        }
        let entry = reconstruct_rgsc_entry_from_seed(seed, self.min_turn, self.max_turn, data)?;
        let ok = self.buf.push(
            entry.priority,
            entry.turn,
            entry.state,
            entry.history,
            entry.knowledge,
            rng,
        );
        if ok {
            self.ingested += 1;
        }
        Ok(ok)
    }

    /// Push an already-constructed `RgscEntry` after strict fail-closed source validation.
    pub fn push_clean_entry(
        &mut self,
        entry: RgscEntry,
        meta: &SearchRgscSourceMeta,
        rng: &mut GameRng,
    ) -> Result<bool, String> {
        if let Err(e) = validate_clean_search_source(meta) {
            self.rejected_v7_turbo += 1;
            return Err(e);
        }
        if entry.turn < self.min_turn || entry.turn > self.max_turn {
            return Err(format!(
                "Search-RGSC entry turn={} outside [{}, {}]",
                entry.turn, self.min_turn, self.max_turn
            ));
        }
        if entry.state.over {
            return Err("Search-RGSC entry cannot be terminal".to_string());
        }
        let ok = self.buf.push(
            entry.priority,
            entry.turn,
            entry.state,
            entry.history,
            entry.knowledge,
            rng,
        );
        if ok {
            self.ingested += 1;
        }
        Ok(ok)
    }

    /// Decide whether a resetting episode should restart from a Search-RGSC snapshot.
    /// When `self.prob == 0.0`, returns `false` immediately WITHOUT consuming `rng`!
    #[inline]
    pub fn should_restart(&mut self, rng: &mut GameRng) -> bool {
        if self.prob <= 0.0 || self.buf.is_empty() {
            self.turn0_resets += 1;
            return false;
        }
        if rng_uniform_f32(rng) < self.prob {
            true
        } else {
            self.turn0_resets += 1;
            false
        }
    }

    /// Pop one 25-map uniform stratified `TTL = 1` entry and causally re-determinize it.
    pub fn pop_and_prepare(
        &mut self,
        collect_history: bool,
        rng: &mut GameRng,
        data: &GameData,
    ) -> Option<(GameState, PublicHistoryTracker, [PublicKnowledgeTracker; N_PLAYERS], u16)> {
        let entry = self.buf.pop_prioritized(rng)?;
        let turn = entry.turn;
        let map_idx = (entry.state.seat_maps[0] as usize).min(RGSC_NUM_MAPS - 1);
        let (det_state, hist, know) = prepare_search_rgsc_restart(entry, collect_history, rng, data);
        self.restarts += 1;
        self.map_pop_counts[map_idx] += 1;
        Some((det_state, hist, know, turn))
    }

    pub fn stats(&self) -> SearchRgscStats {
        SearchRgscStats {
            prob: self.prob,
            min_turn: self.min_turn,
            max_turn: self.max_turn,
            buf_len: self.buf.len(),
            ingested: self.ingested,
            rejected_v7_turbo: self.rejected_v7_turbo,
            restarts: self.restarts,
            turn0_resets: self.turn0_resets,
            map_pop_counts: self.map_pop_counts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;

    /// Play a deterministic game until acting seat reaches `target_turn` and return exact actions.
    fn rollout_actions_to_turn(
        deal_seed: u64,
        map_id: MapId,
        target_turn: u16,
        data: &GameData,
    ) -> Option<(Vec<u16>, u64)> {
        let mut st = engine::new_game_with_map(deal_seed, map_id, data, false);
        let mut rng = GameRng::fast(deal_seed ^ 0x9E37_79B9);
        let mut actions = Vec::new();
        for _ in 0..800 {
            if st.over {
                return None;
            }
            let actor = engine::to_move(&st) as usize;
            let opts = engine::legal_options(&st, data);
            if opts.is_empty() {
                return None;
            }
            if st.players[actor].turns_taken >= target_turn && opts.len() > 1 {
                return Some((actions, st.hidden_reveal_epoch));
            }
            let idx = rng.randrange(opts.len());
            actions.push(idx as u16);
            engine::step_trusted(&mut st, &opts[idx], data);
        }
        None
    }

    #[test]
    fn fail_closed_rejects_all_v7_turbo_sources_and_heuristics() {
        for bad_tag in [
            "",
            "v7_turbo",
            "V7_TURBO_fast",
            "v7turbo_20k",
            "step5t_t2_funnel",
            "custom_turbo_run",
            "unknown_source",
        ] {
            let meta = SearchRgscSourceMeta::clean(bad_tag);
            assert!(
                validate_clean_search_source(&meta).is_err(),
                "must fail-closed reject source_tag={bad_tag:?}"
            );
        }

        // Valid tag + v7_turbo heuristic magic constants MUST ALSO fail closed!
        let mut m_race = SearchRgscSourceMeta::clean("v8_macro_fast");
        m_race.race_eps = 0.095;
        assert!(validate_clean_search_source(&m_race).is_err());

        let mut m_subh = SearchRgscSourceMeta::clean("v8_macro_fast");
        m_subh.sub_horizon_turns = 7;
        assert!(validate_clean_search_source(&m_subh).is_err());

        let mut m_t2r = SearchRgscSourceMeta::clean("v43_fast");
        m_t2r.top_two_racing = true;
        assert!(validate_clean_search_source(&m_t2r).is_err());

        let mut m_mcp = SearchRgscSourceMeta::clean("pcr_a0");
        m_mcp.min_cand_prob = 0.008;
        assert!(validate_clean_search_source(&m_mcp).is_err());

        // Clean approved sources MUST pass!
        for ok_tag in [
            "pcr_a0",
            "v43_fast",
            "v43_titan",
            "v8_macro_fast",
            "v8_macro_online_med",
            "v8_macro_online_high",
            "v8_macro_titan",
        ] {
            let meta = SearchRgscSourceMeta::clean(ok_tag);
            assert!(
                validate_clean_search_source(&meta).is_ok(),
                "approved clean source {ok_tag:?} must pass"
            );
        }
    }

    #[test]
    fn replay_reconstruction_determinize_zero_conflicts_and_epoch_preserved() {
        let gd = game_data();
        let (actions, expected_epoch) =
            rollout_actions_to_turn(20365101, MapId::Map0, 12, gd).expect("reached T12");
        let seed = SearchTrajectorySeed {
            deal_seed: 20365101,
            map_id: MapId::Map0,
            seat_maps: None,
            actions,
            priority: 1.5,
            source_meta: SearchRgscSourceMeta::clean("v8_macro_fast"),
        };
        let entry = reconstruct_rgsc_entry_from_seed(&seed, 10, 28, gd).expect("reconstruct ok");
        assert!((10..=28).contains(&entry.turn));
        assert_eq!(entry.state.hidden_reveal_epoch, expected_epoch);

        let actor = engine::to_move(&entry.state) as usize;
        let other = 1 - actor;
        let pre_display = entry.state.display;
        let pre_actor_hand = entry.state.players[actor].hand.clone();
        let pre_epoch = entry.state.hidden_reveal_epoch;
        let pre_known_opp_hand = entry.knowledge[actor].sanitized_public_hand(gd);

        let mut det_rng = GameRng::fast(20365199);
        let (det_st, _hist, post_know) = prepare_search_rgsc_restart(entry, true, &mut det_rng, gd);

        // 1. Public display & actor's own hand preserved 100%; non-acting private final discards cleared!
        assert_eq!(det_st.display, pre_display);
        assert_eq!(det_st.players[actor].hand, pre_actor_hand);
        assert!(post_know[other].self_discarded_final_bottom.is_empty());
        assert!(post_know[other].self_discarded_final_pile.is_empty());
        // 2. hidden_reveal_epoch preserved (monotonic >= pre_epoch, never silently reset to 0!)
        assert!(det_st.hidden_reveal_epoch >= pre_epoch);
        // 3. Zero Zone-2/Zone-5 known-card conflicts: every card known to be in opp's public hand
        //    MUST actually reside in det_st.players[other].hand!
        let mut opp_hand_rem = det_st.players[other].hand.clone();
        for cid in pre_known_opp_hand {
            let pos = opp_hand_rem.iter().position(|&x| x == cid);
            assert!(
                pos.is_some(),
                "Zone-2/Zone-5 known-card conflict: known opp card {cid:?} missing after constrained_determinize_v2!"
            );
            opp_hand_rem.swap_remove(pos.unwrap());
        }
    }

    #[test]
    fn seed_buffer_25map_skew_le_105x_turn0_share_and_prob0_noop() {
        let gd = game_data();
        let mut rng = GameRng::fast(20365200);
        let mut buf = SearchRgscSeedBuffer::new(2500, 10, 28, 0.25).expect("valid prob");

        // Build 25 clean midgame entries (1 per map) and push with extreme 10x PlanA skew!
        let mut map_entries: Vec<RgscEntry> = Vec::with_capacity(RGSC_NUM_MAPS);
        for mi in 0..RGSC_NUM_MAPS {
            let map_id = MapId::ALL_25[mi];
            let mut found = None;
            for tries in 0..12u64 {
                let ds = 20365300 + (mi as u64) * 32 + tries;
                if let Some((acts, _)) = rollout_actions_to_turn(ds, map_id, 11, gd) {
                    let s = SearchTrajectorySeed {
                        deal_seed: ds,
                        map_id,
                        seat_maps: None,
                        actions: acts,
                        priority: if map_id == MapId::PlanA { 10.0 } else { 1.0 },
                        source_meta: SearchRgscSourceMeta::clean("pcr_a0"),
                    };
                    if let Ok(e) = reconstruct_rgsc_entry_from_seed(&s, 10, 28, gd) {
                        found = Some(e);
                        break;
                    }
                }
            }
            map_entries.push(found.expect("built midgame entry for every map"));
        }

        let clean_meta = SearchRgscSourceMeta::clean("v8_macro_fast");
        for wave in 0..40usize {
            for (mi, base_e) in map_entries.iter().enumerate() {
                let reps = if MapId::ALL_25[mi] == MapId::PlanA { 10 } else { 2 };
                for r in 0..reps {
                    let mut e = base_e.clone();
                    e.turn = 10 + ((wave * 3 + mi + r) % 19) as u16;
                    let _ = buf.push_clean_entry(e, &clean_meta, &mut rng).unwrap();
                }
            }
        }

        // Simulate 2,500 resets at search_rgsc_prob=0.25 -> verify ~75% Turn-0 share AND 25-map skew <= 1.05x!
        let mut n_restarts = 0usize;
        let mut n_turn0 = 0usize;
        for _ in 0..2500 {
            if buf.should_restart(&mut rng) {
                if buf.pop_and_prepare(true, &mut rng, gd).is_some() {
                    n_restarts += 1;
                }
            } else {
                n_turn0 += 1;
            }
        }
        let turn0_frac = n_turn0 as f64 / 2500.0;
        assert!(
            (0.71..=0.79).contains(&turn0_frac),
            "Expected ~75% Turn-0 share at p=0.25, got {turn0_frac:.3} (restarts={n_restarts})"
        );
        let st = buf.stats();
        let min_m = *st.map_pop_counts.iter().min().unwrap();
        let max_m = *st.map_pop_counts.iter().max().unwrap();
        assert!(min_m >= 20, "all 25 maps must be deeply sampled, min={min_m}");
        let skew = (max_m as f64) / (min_m as f64);
        assert!(
            skew <= 1.05,
            "25-map round-robin pop counts must keep skew <= 1.05x under 10x PlanA skew (min={min_m}, max={max_m}, skew={skew:.4})"
        );

        // Exact prob == 0.0 no-op: NEVER restarts and NEVER consumes rng!
        buf.set_prob(0.0).unwrap();
        let rng_before = rng.clone();
        for _ in 0..50 {
            assert!(!buf.should_restart(&mut rng));
        }
        assert_eq!(rng, rng_before, "prob==0.0 must not touch rng state");
    }
}
