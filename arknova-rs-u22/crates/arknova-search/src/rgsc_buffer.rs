//! Zero-overhead `TTL = 1` Single-Trajectory 2D `(Turn-Stratum, MapId)` Stratified RGSC
//! Prioritized Regret Buffer (PRB) for Universal `PpoVecEnv` (`2P / 3P / 4P`).

use arknova_core::ids::{ActionKind, CardId, MapId};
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
    pub knowledge: Vec<PublicKnowledgeTracker>,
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

    pub fn push(
        &mut self,
        priority: f32,
        turn: u16,
        state: GameState,
        history: PublicHistoryTracker,
        knowledge: Vec<PublicKnowledgeTracker>,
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
