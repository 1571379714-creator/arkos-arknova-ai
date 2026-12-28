//! Zero-overhead `TTL = 1` Single-Trajectory Turn-Stratified RGSC Prioritized Regret Buffer (PRB)
//! for `PpoVecEnv`.
//!
//! Design guarantees (Red-Team `#267`, `#286`, and `RT-02` remediation):
//! 1. **Deterministic Action-Step Filtering**: ONLY admits transitions from strategic actor decision
//!    frames (`Turn` excluding `Cards`, `ActBuild`, `ActAnimals`, `ActSponsors`, `ActAssociation`,
//!    `Upgrade`, `UpgradeOrWorker`) where `deck.len()`, `final_deck.len()`, `display`, AND `rng`
//!    are 100% unchanged across the step — strictly excluding card draw / display refill / shuffle /
//!    random pilfer luck noise!
//! 2. **Full `PublicHistoryTracker` + `PublicKnowledgeTracker` Preservation (`RT-64`)**: Every
//!    `RgscEntry` stores the exact pre-decision `PublicHistoryTracker` and per-seat
//!    `PublicKnowledgeTracker` alongside `GameState`, and RGSC restarts re-determinize via
//!    `constrained_determinize_v2` so hidden cards stay 100% physically consistent with public
//!    history and observed public deductions (ZERO causal decoupling!).
//! 3. **2D `(Turn-Stratum, MapId)` Stratified Capacity & Sampling (`RT-70`)**:
//!    Partitions `[min_turn..=max_turn]` into `K = 4` turn strata AND partitions each turn stratum
//!    by `MapId` (`0..25`) with fair per-map quotas. Neither late-turn TD^2 spikes (`T=27..30`)
//!    nor fast high-variance maps (`PlanA`) can crowd out midgame strata or slow maps (`Plan13`).
//!    `pop_prioritized` selects uniformly among non-empty turn strata, then uniformly among
//!    non-empty maps within that stratum, then samples by `(priority + 1e-6)^0.6` within the cell.
//! 4. **Strict `TTL = 1` Single-Pop Deletion**: Every sampled restart state is permanently popped
//!    via `swap_remove` (never replayed twice) and immediately re-determinized via
//!    `determinize::constrained_determinize_v2` before continuing a single trajectory.

use arknova_core::ids::{ActionKind, CardId, MapId, N_PLAYERS};
use arknova_core::public_events::PublicKnowledgeTracker;
use arknova_core::public_history::PublicHistoryTracker;
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_core::tables as T;

/// Number of equal-capacity turn strata partitioning `[min_turn..=max_turn]`.
pub const RGSC_NUM_STRATA: usize = 4;

/// Number of map buckets per turn stratum (`MapId::COUNT = 25`).
pub const RGSC_NUM_MAPS: usize = MapId::COUNT;

/// One snapshot stored inside the 2D `(turn_stratum, map_id)` Prioritized Regret Buffer.
#[derive(Clone)]
pub struct RgscEntry {
    pub priority: f32,
    pub turn: u16,
    pub state: GameState,
    pub history: PublicHistoryTracker,
    pub knowledge: [PublicKnowledgeTracker; N_PLAYERS],
}

/// Cumulative & live Turn-Stratified RGSC statistics exposed via `PpoVecEnv::rgsc_stats()`.
#[derive(Copy, Clone, Debug, Default)]
pub struct RgscStats {
    pub enabled: bool,
    pub restart_prob: f32,
    pub min_turn: u16,
    pub max_turn: u16,
    pub max_buf: usize,
    pub prb_len: usize,
    pub pushed: u64,
    pub popped: u64,
    pub det_skipped_rng: u64,
    pub restarts: u64,
    pub turn0_resets: u64,
    pub mean_restart_turn: f64,
    pub mean_prb_priority: f64,
    pub turn0_t10_games: u64,
    pub turn0_t10_appeal_mean: f64,
    pub turn0_t10_cons_mean: f64,
}

/// Pre-step gate: returns `true` iff the top frame & chosen action represent a strategic
/// deterministic actor decision eligible for regret capture (excluding card-drawing frames).
#[inline]
pub fn is_rgsc_candidate_step(state: &GameState, chosen: &ActionKey) -> bool {
    match state.stack.last() {
        Some(Frame::Turn { .. }) => !matches!(
            *chosen,
            ActionKey::Act {
                action: ActionKind::Cards,
                ..
            }
        ),
        Some(
            Frame::ActBuild { .. }
            | Frame::ActAnimals { .. }
            | Frame::ActSponsors { .. }
            | Frame::ActAssociation { .. }
            | Frame::Upgrade { .. }
            | Frame::UpgradeOrWorker { .. },
        ) => true,
        _ => false,
    }
}

/// Exact post-step determinism verifier: returns `true` iff ZERO random draw, display refill,
/// final-deck draw, reshuffle, or random pilfer occurred during the transition!
#[inline]
pub fn is_deterministic_transition(
    pre_deck_len: usize,
    pre_fdeck_len: usize,
    pre_display: &[Option<CardId>; T::DISPLAY_SIZE],
    pre_rng: &GameRng,
    post: &GameState,
) -> bool {
    post.deck.len() == pre_deck_len
        && post.final_deck.len() == pre_fdeck_len
        && post.display == *pre_display
        && post.rng == *pre_rng
}

/// Draw a uniform float in `[0.0, 1.0)` from `GameRng`.
#[inline]
pub fn rng_uniform_f32(rng: &mut GameRng) -> f32 {
    const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
    (rng.randrange(1 << 24) as f32) * SCALE
}

/// Bounded `O(1)` 2D `(turn_stratum, map_id)` Prioritized Regret Buffer with strict `TTL = 1`.
pub struct RgscBuffer {
    max_buf: usize,
    min_turn: u16,
    max_turn: u16,
    n_strata: usize,
    stratum_caps: [usize; RGSC_NUM_STRATA],
    stratum_lens: [usize; RGSC_NUM_STRATA],
    strata: [[Vec<RgscEntry>; RGSC_NUM_MAPS]; RGSC_NUM_STRATA],
    total_len: usize,
    priority_sum: f64,
    pushed: u64,
    popped: u64,
    map_cursor: usize,
}

impl RgscBuffer {
    pub fn new(max_buf: usize) -> Self {
        Self::new_stratified(max_buf, 12, 30)
    }

    pub fn new_stratified(max_buf: usize, min_turn: u16, max_turn: u16) -> Self {
        let cap = max_buf.max(1);
        let eff_max = max_turn.max(min_turn);
        let span = (eff_max - min_turn) as usize + 1;
        let n_strata = if cap >= RGSC_NUM_STRATA && span >= RGSC_NUM_STRATA {
            RGSC_NUM_STRATA
        } else {
            1
        };
        let mut stratum_caps = [0usize; RGSC_NUM_STRATA];
        let base_cap = cap / n_strata;
        let rem = cap % n_strata;
        for (i, c) in stratum_caps.iter_mut().take(n_strata).enumerate() {
            *c = base_cap + usize::from(i < rem);
        }
        Self {
            max_buf: cap,
            min_turn,
            max_turn: eff_max,
            n_strata,
            stratum_caps,
            stratum_lens: [0usize; RGSC_NUM_STRATA],
            strata: std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
            total_len: 0,
            priority_sum: 0.0,
            pushed: 0,
            popped: 0,
            map_cursor: 0,
        }
    }

    #[inline]
    fn stratum_of(&self, turn: u16) -> usize {
        if self.n_strata <= 1 || self.max_turn <= self.min_turn {
            return 0;
        }
        let clamped = turn.clamp(self.min_turn, self.max_turn);
        let span = (self.max_turn - self.min_turn) as usize + 1;
        let offset = (clamped - self.min_turn) as usize;
        ((offset * self.n_strata) / span).min(self.n_strata - 1)
    }

    #[inline]
    fn map_bucket_of(state: &GameState) -> usize {
        (state.seat_maps[0] as usize).min(RGSC_NUM_MAPS - 1)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.total_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    #[inline]
    pub fn stratum_lens(&self) -> [usize; RGSC_NUM_STRATA] {
        self.stratum_lens
    }

    #[inline]
    pub fn max_buf(&self) -> usize {
        self.max_buf
    }

    #[inline]
    pub fn pushed(&self) -> u64 {
        self.pushed
    }

    #[inline]
    pub fn popped(&self) -> u64 {
        self.popped
    }

    #[inline]
    pub fn mean_priority(&self) -> f64 {
        if self.total_len == 0 {
            0.0
        } else {
            (self.priority_sum / self.total_len as f64).max(0.0)
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.strata {
            for b in s.iter_mut() {
                b.clear();
            }
        }
        self.stratum_lens = [0usize; RGSC_NUM_STRATA];
        self.total_len = 0;
        self.priority_sum = 0.0;
    }

    #[inline]
    fn pick_min_priority_victim(bucket: &[RgscEntry], rng: &mut GameRng) -> (usize, f32) {
        let n = bucket.len();
        let mut victim_idx = rng.randrange(n);
        let mut victim_p = bucket[victim_idx].priority;
        for _ in 1..8 {
            let idx = rng.randrange(n);
            let ep = bucket[idx].priority;
            if ep < victim_p {
                victim_p = ep;
                victim_idx = idx;
            }
        }
        (victim_idx, victim_p)
    }

    /// Push a pre-decision `(GameState, PublicHistoryTracker, [PublicKnowledgeTracker; N_PLAYERS])`
    /// with `priority = td_drop` into its 2D `(turn_stratum, map_id)` cell.
    /// Guarantees fair per-map quota within every turn stratum so neither late-turn spikes nor
    /// fast high-variance maps (`PlanA`) can starve midgame strata or slow maps (`Plan13`).
    pub fn push(
        &mut self,
        priority: f32,
        turn: u16,
        state: GameState,
        history: PublicHistoryTracker,
        knowledge: [PublicKnowledgeTracker; N_PLAYERS],
        rng: &mut GameRng,
    ) -> bool {
        if !priority.is_finite() || priority < 0.0 {
            return false;
        }
        let p = priority;
        let s_idx = self.stratum_of(turn);
        let m_idx = Self::map_bucket_of(&state);
        let s_cap = self.stratum_caps[s_idx];
        let s_len = self.stratum_lens[s_idx];
        let cells = &mut self.strata[s_idx];

        let mut active_maps = 0usize;
        let mut max_m = 0usize;
        let mut max_m_len = 0usize;
        for (mi, b) in cells.iter().enumerate() {
            if !b.is_empty() {
                active_maps += 1;
                if b.len() > max_m_len {
                    max_m_len = b.len();
                    max_m = mi;
                }
            }
        }
        let k_maps = active_maps + usize::from(cells[m_idx].is_empty());
        let fair_cap = (s_cap / k_maps.max(1)).max(1);

        if cells[m_idx].len() < fair_cap && s_len < s_cap {
            cells[m_idx].push(RgscEntry {
                priority: p,
                turn,
                state,
                history,
                knowledge,
            });
            self.stratum_lens[s_idx] += 1;
            self.total_len += 1;
            self.priority_sum += p as f64;
            self.pushed += 1;
            return true;
        }

        if cells[m_idx].len() < fair_cap && max_m_len > fair_cap {
            // Rebalance quota: evict lowest-priority entry from the most over-represented map
            // so newly arriving / slower maps always claim their fair share in this turn stratum.
            let (v_idx, v_p) = Self::pick_min_priority_victim(&cells[max_m], rng);
            let _ = cells[max_m].swap_remove(v_idx);
            self.priority_sum = (self.priority_sum - v_p as f64 + p as f64).max(0.0);
            cells[m_idx].push(RgscEntry {
                priority: p,
                turn,
                state,
                history,
                knowledge,
            });
            self.pushed += 1;
            return true;
        }

        if !cells[m_idx].is_empty() {
            // Map cell at or above fair quota: 8-way tournament eviction strictly within this map cell.
            let (v_idx, v_p) = Self::pick_min_priority_victim(&cells[m_idx], rng);
            if p > v_p {
                self.priority_sum = (self.priority_sum - v_p as f64 + p as f64).max(0.0);
                cells[m_idx][v_idx] = RgscEntry {
                    priority: p,
                    turn,
                    state,
                    history,
                    knowledge,
                };
                self.pushed += 1;
                return true;
            }
            return false;
        }

        // Degenerate tiny-capacity case (`s_cap < k_maps`): evict lowest-priority entry across stratum if beaten.
        let mut non_empty = [0usize; RGSC_NUM_MAPS];
        let mut n_ne = 0usize;
        for (mi, b) in cells.iter().enumerate() {
            if !b.is_empty() {
                non_empty[n_ne] = mi;
                n_ne += 1;
            }
        }
        if n_ne == 0 {
            return false;
        }
        let mut best_m = non_empty[rng.randrange(n_ne)];
        let mut best_idx = rng.randrange(cells[best_m].len());
        let mut best_p = cells[best_m][best_idx].priority;
        for _ in 1..8 {
            let cm = non_empty[rng.randrange(n_ne)];
            let ci = rng.randrange(cells[cm].len());
            let cp = cells[cm][ci].priority;
            if cp < best_p {
                best_m = cm;
                best_idx = ci;
                best_p = cp;
            }
        }
        if p > best_p {
            let _ = cells[best_m].swap_remove(best_idx);
            self.priority_sum = (self.priority_sum - best_p as f64 + p as f64).max(0.0);
            cells[m_idx].push(RgscEntry {
                priority: p,
                turn,
                state,
                history,
                knowledge,
            });
            self.pushed += 1;
            true
        } else {
            false
        }
    }

    /// Sample and PERMANENTLY REMOVE (`TTL = 1`) one entry:
    /// 1. Round-robin across all non-empty maps (`RT-70`, guarantees exact 1/M low-discrepancy
    ///    map quota with zero fast-map bias and zero binomial variance);
    /// 2. Select uniformly across all non-empty turn strata for that map (`0..n_strata`);
    /// 3. Weight candidates within that `(turn_stratum, map_id)` cell by `(priority + 1e-6)^0.6`.
    pub fn pop_prioritized(&mut self, rng: &mut GameRng) -> Option<RgscEntry> {
        if self.total_len == 0 {
            return None;
        }
        let start = self.map_cursor % RGSC_NUM_MAPS;
        let mut chosen_m = None;
        for off in 0..RGSC_NUM_MAPS {
            let mi = (start + off) % RGSC_NUM_MAPS;
            if (0..self.n_strata).any(|si| !self.strata[si][mi].is_empty()) {
                chosen_m = Some(mi);
                self.map_cursor = (mi + 1) % RGSC_NUM_MAPS;
                break;
            }
        }
        let m_idx = chosen_m?;

        let mut non_empty_s = [0usize; RGSC_NUM_STRATA];
        let mut n_ne_s = 0usize;
        for (si, row) in self.strata.iter().enumerate().take(self.n_strata) {
            if !row[m_idx].is_empty() {
                non_empty_s[n_ne_s] = si;
                n_ne_s += 1;
            }
        }
        if n_ne_s == 0 {
            return None;
        }
        let s_idx = non_empty_s[rng.randrange(n_ne_s)];
        let bucket = &mut self.strata[s_idx][m_idx];
        let n = bucket.len();
        let chosen = if n == 1 {
            0
        } else {
            let k = n.min(16);
            let mut idxs = [0usize; 16];
            let mut weights = [0.0f64; 16];
            let mut wsum = 0.0f64;
            if n <= 16 {
                for (i, (idx_slot, w_slot)) in
                    idxs.iter_mut().zip(weights.iter_mut()).take(n).enumerate()
                {
                    *idx_slot = i;
                    let w = ((bucket[i].priority as f64).max(0.0) + 1e-6).powf(0.6);
                    *w_slot = w;
                    wsum += w;
                }
            } else {
                for (idx_slot, w_slot) in idxs.iter_mut().zip(weights.iter_mut()).take(k) {
                    let idx = rng.randrange(n);
                    *idx_slot = idx;
                    let w = ((bucket[idx].priority as f64).max(0.0) + 1e-6).powf(0.6);
                    *w_slot = w;
                    wsum += w;
                }
            }
            let target = (rng_uniform_f32(rng) as f64) * wsum;
            let mut acc = 0.0f64;
            let mut pick = idxs[k - 1];
            for (&idx, &w) in idxs.iter().zip(weights.iter()).take(k) {
                acc += w;
                if target <= acc {
                    pick = idx;
                    break;
                }
            }
            pick
        };
        let entry = bucket.swap_remove(chosen);
        self.stratum_lens[s_idx] -= 1;
        self.total_len -= 1;
        self.priority_sum = (self.priority_sum - entry.priority as f64).max(0.0);
        if self.total_len == 0 {
            self.priority_sum = 0.0;
        }
        self.popped += 1;
        Some(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::engine;
    use arknova_core::ids::MapId;

    fn dummy_knowledge() -> [PublicKnowledgeTracker; N_PLAYERS] {
        [
            PublicKnowledgeTracker::new_for_players(0, N_PLAYERS as u8),
            PublicKnowledgeTracker::new_for_players(1, N_PLAYERS as u8),
        ]
    }

    #[test]
    fn rgsc_buffer_ttl1_and_bounded_priority_eviction() {
        let gd = game_data();
        let base = engine::new_game_with_map(20269921, MapId::Map0, gd, false);
        let hist = PublicHistoryTracker::new();
        let know = dummy_knowledge();
        let mut rng = GameRng::fast(42);
        let mut buf = RgscBuffer::new_stratified(4, 12, 30);
        assert!(buf.is_empty());

        // Fill 1 entry into each of the 4 turn strata across [12..=30]
        let init_turns = [13u16, 18, 23, 28];
        for (i, &t) in init_turns.iter().enumerate() {
            assert!(buf.push(
                0.05 + 0.01 * i as f32,
                t,
                base.clone(),
                hist.clone(),
                know.clone(),
                &mut rng
            ));
        }
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.pushed(), 4);

        // Higher-priority entry in stratum 2 (turn 22) evicts stratum 2 while keeping len == max_buf
        assert!(buf.push(0.90, 22, base.clone(), hist.clone(), know.clone(), &mut rng));
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.pushed(), 5);
        // Very low priority below stratum 0 entry is rejected
        assert!(!buf.push(0.001, 15, base.clone(), hist.clone(), know.clone(), &mut rng));
        assert_eq!(buf.len(), 4);

        // Strict TTL=1: exactly 4 pops drain the buffer completely (never replayed!)
        let mut popped_turns = Vec::new();
        while let Some(e) = buf.pop_prioritized(&mut rng) {
            popped_turns.push(e.turn);
        }
        assert_eq!(popped_turns.len(), 4);
        assert!(popped_turns.contains(&22));
        assert!(buf.is_empty());
        assert_eq!(buf.popped(), 4);
        assert!(buf.pop_prioritized(&mut rng).is_none());
    }

    #[test]
    fn rgsc_turn_stratified_resists_late_turn_crowding_out() {
        let gd = game_data();
        let base = engine::new_game_with_map(20269923, MapId::Map0, gd, false);
        let hist = PublicHistoryTracker::new();
        let know = dummy_knowledge();
        let mut rng = GameRng::fast(77);
        let mut buf = RgscBuffer::new_stratified(256, 12, 30);

        // Flood with 2,000 entries where endgame T=27..30 have 50x higher priority than midgame T=12..25
        for i in 0..2000u32 {
            let turn = 12 + (i % 19) as u16;
            let prio = if turn >= 27 { 5.0 } else { 0.10 };
            buf.push(prio, turn, base.clone(), hist.clone(), know.clone(), &mut rng);
        }
        assert_eq!(buf.len(), 256);
        // Every stratum MUST retain full 64-entry quota (late turns CANNOT crowd out midgame!)
        assert_eq!(buf.stratum_lens(), [64, 64, 64, 64]);

        let mut sum_t = 0u64;
        let mut midgame_cnt = 0usize;
        let n_pop = 160usize;
        for _ in 0..n_pop {
            let e = buf.pop_prioritized(&mut rng).expect("non-empty");
            sum_t += e.turn as u64;
            if e.turn <= 25 {
                midgame_cnt += 1;
            }
        }
        let mean_t = sum_t as f64 / n_pop as f64;
        assert!(
            (18.0..=23.5).contains(&mean_t),
            "stratified mean_turn must stay midgame-centered (~21), got {mean_t:.2}"
        );
        assert!(
            midgame_cnt >= 90,
            "midgame turns (T<=25) must represent majority of pops, got {midgame_cnt}/{n_pop}"
        );
    }

    #[test]
    fn rgsc_2d_turn_and_map_stratified_eliminates_fast_map_bias_rt70() {
        let gd = game_data();
        let mut map_states: Vec<GameState> = Vec::with_capacity(MapId::COUNT);
        for mi in 0..MapId::COUNT {
            let map_id = MapId::ALL_25[mi];
            map_states.push(engine::new_game_with_map(20269930 + mi as u64, map_id, gd, false));
        }
        let hist = PublicHistoryTracker::new();
        let know = dummy_knowledge();
        let mut rng = GameRng::fast(202670);
        let mut buf = RgscBuffer::new_stratified(4000, 12, 30);

        // Simulate realistic 25-map steady-state with extreme skew:
        // PlanA arrives 4x more often AND with 10x higher TD priority than slow Plan13!
        let mut wave_seq = 0usize;
        let mut push_wave = |buf: &mut RgscBuffer, rng: &mut GameRng, n_waves: usize| {
            for _ in 0..n_waves {
                let w = wave_seq;
                wave_seq += 1;
                for (mi, ms) in map_states.iter().enumerate().take(MapId::COUNT) {
                    let map_id = MapId::ALL_25[mi];
                    let reps = if map_id == MapId::PlanA {
                        4
                    } else if map_id == MapId::Plan13 {
                        1
                    } else {
                        2
                    };
                    let prio = if map_id == MapId::PlanA {
                        5.0
                    } else if map_id == MapId::Plan13 {
                        0.5
                    } else {
                        1.0
                    };
                    for r in 0..reps {
                        let turn = 12 + ((w * 7 + mi * 3 + r * 5) % 19) as u16;
                        buf.push(
                            prio,
                            turn,
                            ms.clone(),
                            hist.clone(),
                            know.clone(),
                            rng,
                        );
                    }
                }
            }
        };

        // Warm up buffer (every map populates all 4 turn strata)
        push_wave(&mut buf, &mut rng, 16);
        // Steady-state pop & refill across 10,000 pops (refill every 10 pops -> >=1 push per map per 10 pops vs 0.4 pops!)
        let mut pop_counts = [0usize; MapId::COUNT];
        for step in 0..10_000usize {
            if step % 10 == 0 {
                push_wave(&mut buf, &mut rng, 1);
            }
            let e = buf.pop_prioritized(&mut rng).expect("non-empty steady-state buffer");
            pop_counts[e.state.seat_maps[0] as usize] += 1;
        }
        let min_c = *pop_counts.iter().min().unwrap();
        let max_c = *pop_counts.iter().max().unwrap();
        let ratio = (max_c as f64) / (min_c.max(1) as f64);
        assert!(
            ratio < 1.15,
            "RT-70 2D (turn, map) RGSC pop max/min ratio must be < 1.15x, got {ratio:.3}x (min={min_c}, max={max_c}, planA={}, plan13={})",
            pop_counts[MapId::PlanA as usize],
            pop_counts[MapId::Plan13 as usize],
        );
    }

    #[test]
    fn rgsc_candidate_filter_excludes_cards_and_detects_rng_draw() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(20269922, MapId::Map0, gd, false);
        // Complete draft + setup to reach Turn
        for _ in 0..8 {
            let opts = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        let opts = engine::legal_options(&st, gd);

        // Cards action on Turn MUST be excluded!
        if let Some(c_opt) = opts.iter().find(|o| {
            matches!(
                o,
                ActionKey::Act {
                    action: ActionKind::Cards,
                    ..
                }
            )
        }) {
            assert!(!is_rgsc_candidate_step(&st, c_opt));
        }
        // Build action on Turn MUST be eligible & transition deterministically!
        if let Some(b_opt) = opts.iter().find(|o| {
            matches!(
                o,
                ActionKey::Act {
                    action: ActionKind::Build,
                    ..
                }
            )
        }) {
            assert!(is_rgsc_candidate_step(&st, b_opt));
            let pre_deck = st.deck.len();
            let pre_fdeck = st.final_deck.len();
            let pre_disp = st.display;
            let pre_rng = st.rng.clone();
            let mut post = st.clone();
            engine::step_trusted(&mut post, b_opt, gd);
            assert!(is_deterministic_transition(
                pre_deck, pre_fdeck, &pre_disp, &pre_rng, &post
            ));
        }

        // Drawing from deck MUST fail is_deterministic_transition!
        let pre_deck = st.deck.len();
        let pre_fdeck = st.final_deck.len();
        let pre_disp = st.display;
        let pre_rng = st.rng.clone();
        let mut post_draw = st.clone();
        let _ = post_draw.deck.pop();
        assert!(!is_deterministic_transition(
            pre_deck, pre_fdeck, &pre_disp, &pre_rng, &post_draw
        ));

        // Advancing RNG MUST fail is_deterministic_transition!
        let mut post_rng = st.clone();
        let _ = post_rng.rng.randrange(10);
        assert!(!is_deterministic_transition(
            pre_deck, pre_fdeck, &pre_disp, &pre_rng, &post_rng
        ));
    }
}
