//! Zero-overhead `CRN-RGSC` Prioritized Regret Buffer (PRB) for `PpoVecEnv`.
//!
//! Design guarantees (Red-Team `#267` + `#286`):
//! 1. **Deterministic Action-Step Filtering**: ONLY admits transitions from strategic actor decision
//!    frames (`Turn` excluding `Cards`, `ActBuild`, `ActAnimals`, `ActSponsors`, `ActAssociation`,
//!    `Upgrade`, `UpgradeOrWorker`) where `deck.len()`, `final_deck.len()`, `display`, AND `rng`
//!    are 100% unchanged across the step — strictly excluding card draw / display refill / shuffle /
//!    random pilfer luck noise!
//! 2. **Strict `TTL = 1` Single-Pop Deletion**: Every sampled restart state is popped via
//!    `swap_remove` (never replayed twice) and immediately re-determinized via
//!    `determinize::determinize` before starting the episode.
//! 3. **Bounded RAM & `O(1)` Amortized Throughput**: Fixed capacity (`max_buf`, default `16384`,
//!    `<= ~200 MB` RAM) with `O(1)` 8-way tournament eviction when full and `O(1)` 16-way
//!    priority-weighted sampling on pop.

use arknova_core::ids::{ActionKind, CardId};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_core::tables as T;

/// One snapshot stored inside the Prioritized Regret Buffer.
#[derive(Clone)]
pub struct RgscEntry {
    pub priority: f32,
    pub turn: u16,
    pub state: GameState,
}

/// Cumulative & live `CRN-RGSC` statistics exposed via `PpoVecEnv::rgsc_stats()`.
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

/// Bounded `O(1)` Prioritized Regret Buffer with strict `TTL = 1` single-pop eviction.
pub struct RgscBuffer {
    max_buf: usize,
    entries: Vec<RgscEntry>,
    priority_sum: f64,
    pushed: u64,
    popped: u64,
}

impl RgscBuffer {
    pub fn new(max_buf: usize) -> Self {
        let cap = max_buf.max(1);
        Self {
            max_buf: cap,
            entries: Vec::new(),
            priority_sum: 0.0,
            pushed: 0,
            popped: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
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
        if self.entries.is_empty() {
            0.0
        } else {
            (self.priority_sum / self.entries.len() as f64).max(0.0)
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.priority_sum = 0.0;
    }

    /// Push a pre-decision `GameState` with `priority = td_drop`.
    /// When full, performs `O(1)` 8-way tournament eviction of the lowest-priority entry iff
    /// `priority > victim.priority`. Returns `true` if admitted.
    pub fn push(&mut self, priority: f32, turn: u16, state: GameState, rng: &mut GameRng) -> bool {
        if !priority.is_finite() || priority < 0.0 {
            return false;
        }
        let p = priority;
        if self.entries.len() < self.max_buf {
            self.entries.push(RgscEntry {
                priority: p,
                turn,
                state,
            });
            self.priority_sum += p as f64;
            self.pushed += 1;
            return true;
        }
        // Full: sample K=8 slots and evict the lowest-priority victim if strictly beaten
        let n = self.entries.len();
        let mut victim_idx = rng.randrange(n);
        let mut victim_p = self.entries[victim_idx].priority;
        for _ in 1..8 {
            let idx = rng.randrange(n);
            let ep = self.entries[idx].priority;
            if ep < victim_p {
                victim_p = ep;
                victim_idx = idx;
            }
        }
        if p > victim_p {
            self.priority_sum = (self.priority_sum - victim_p as f64 + p as f64).max(0.0);
            self.entries[victim_idx] = RgscEntry {
                priority: p,
                turn,
                state,
            };
            self.pushed += 1;
            true
        } else {
            false
        }
    }

    /// Sample and PERMANENTLY REMOVE (`TTL = 1`) one entry weighted by `(priority + 1e-6)^0.6`
    /// over a 16-candidate `O(1)` tournament pool (or all entries when `len <= 16`).
    pub fn pop_prioritized(&mut self, rng: &mut GameRng) -> Option<RgscEntry> {
        let n = self.entries.len();
        if n == 0 {
            return None;
        }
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
                    let w = ((self.entries[i].priority as f64).max(0.0) + 1e-6).powf(0.6);
                    *w_slot = w;
                    wsum += w;
                }
            } else {
                for (idx_slot, w_slot) in idxs.iter_mut().zip(weights.iter_mut()).take(k) {
                    let idx = rng.randrange(n);
                    *idx_slot = idx;
                    let w = ((self.entries[idx].priority as f64).max(0.0) + 1e-6).powf(0.6);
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
        let entry = self.entries.swap_remove(chosen);
        self.priority_sum = (self.priority_sum - entry.priority as f64).max(0.0);
        if self.entries.is_empty() {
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

    #[test]
    fn rgsc_buffer_ttl1_and_bounded_priority_eviction() {
        let gd = game_data();
        let base = engine::new_game_with_map(20269921, MapId::Map0, gd, false);
        let mut rng = GameRng::fast(42);
        let mut buf = RgscBuffer::new(4);
        assert!(buf.is_empty());

        // Fill capacity=4 with low priorities
        for i in 0..4u16 {
            assert!(buf.push(0.05 + 0.01 * i as f32, 12 + i, base.clone(), &mut rng));
        }
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.pushed(), 4);

        // Higher-priority entry evicts a lower-priority entry while keeping len == max_buf
        assert!(buf.push(0.90, 22, base.clone(), &mut rng));
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.pushed(), 5);
        // Very low priority below all entries is rejected
        assert!(!buf.push(0.001, 15, base.clone(), &mut rng));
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
