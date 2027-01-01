//! Compact pure-Rust FIFO ring `ReplayBuffer` storing raw `SelfPlaySample`s (~5.5 KB/sample)
//! and encoding random `B=512..1024` training mini-batches on the fly via `rayon` (~3.2 ms).

use crate::batch_pool::{GumbelBatchPool, SelfPlaySample};
use arknova_core::data::GameData;
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, GameState};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatch};

/// Flat encoded training mini-batch + all Phase 3 targets (Policy, WDL, HL-Gauss Margin, KataGo Aux).
pub struct SampledBatch {
    pub encoded: EncodedBatch,
    pub improved_policy: Vec<f32>,
    pub outcome_win: Vec<i8>,
    pub vp_margin: Vec<i16>,
    pub my_final_vp: Vec<i16>,
    pub opp_final_vp: Vec<i16>,
    pub my_final_cons: Vec<i16>,
    pub opp_final_cons: Vec<i16>,
    pub turns_remaining: Vec<u16>,
    pub turn_number: Vec<u16>,
    pub my_final_upgrades: Vec<u8>,
    pub opp_final_upgrades: Vec<u8>,
    pub my_base_projects: Vec<u8>,
    pub opp_base_projects: Vec<u8>,
    pub is_full_search: Vec<u8>,
    pub actor: Vec<u8>,
}

/// Encode a slice of `&SelfPlaySample` references in parallel into a flat `SampledBatch`.
pub fn encode_sample_refs(
    samples: &[&SelfPlaySample],
    pool: &rayon::ThreadPool,
    privileged: bool,
    v18_housing: bool,
    data: &GameData,
) -> SampledBatch {
    let n = samples.len();
    let enc_cfg = EncodeConfig {
        max_seats: 2,
        privileged,
        compact_option_cells: true,
        omit_option_effects: true,
        v18_housing,
        euclid_rel_seat: false,
    };
    let items: Vec<(&GameState, &[ActionKey])> = samples
        .iter()
        .map(|s| (&s.state, s.options.as_slice()))
        .collect();
    let encoded = pool.install(|| encode_batch(&items, enc_cfg, data));

    let mut improved_policy = Vec::with_capacity(encoded.total_options);
    let mut outcome_win = Vec::with_capacity(n);
    let mut vp_margin = Vec::with_capacity(n);
    let mut my_final_vp = Vec::with_capacity(n);
    let mut opp_final_vp = Vec::with_capacity(n);
    let mut my_final_cons = Vec::with_capacity(n);
    let mut opp_final_cons = Vec::with_capacity(n);
    let mut turns_remaining = Vec::with_capacity(n);
    let mut turn_number = Vec::with_capacity(n);
    let mut my_final_upgrades = Vec::with_capacity(n);
    let mut opp_final_upgrades = Vec::with_capacity(n);
    let mut my_base_projects = Vec::with_capacity(n);
    let mut opp_base_projects = Vec::with_capacity(n);
    let mut is_full_search = Vec::with_capacity(n);
    let mut actor = Vec::with_capacity(n);

    for s in samples {
        improved_policy.extend_from_slice(&s.improved_policy);
        outcome_win.push(s.outcome_win);
        vp_margin.push(s.vp_margin);
        my_final_vp.push(s.my_final_vp);
        opp_final_vp.push(s.opp_final_vp);
        my_final_cons.push(s.my_final_cons);
        opp_final_cons.push(s.opp_final_cons);
        turns_remaining.push(s.turns_remaining);
        turn_number.push(s.turn_number);
        my_final_upgrades.push(s.my_final_upgrades);
        opp_final_upgrades.push(s.opp_final_upgrades);
        my_base_projects.push(s.my_base_projects);
        opp_base_projects.push(s.opp_base_projects);
        is_full_search.push(u8::from(s.is_full_search));
        actor.push(s.actor);
    }

    SampledBatch {
        encoded,
        improved_policy,
        outcome_win,
        vp_margin,
        my_final_vp,
        opp_final_vp,
        my_final_cons,
        opp_final_cons,
        turns_remaining,
        turn_number,
        my_final_upgrades,
        opp_final_upgrades,
        my_base_projects,
        opp_base_projects,
        is_full_search,
        actor,
    }
}

pub struct ReplayBuffer {
    buf: Vec<SelfPlaySample>,
    capacity: usize,
    write_pos: usize,
    total_pushed: u64,
    total_full_pushed: u64,
    pool: rayon::ThreadPool,
}

impl ReplayBuffer {
    pub fn new(capacity: usize, num_threads: usize) -> Self {
        let cap = capacity.max(1024);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
            .expect("failed to build replay rayon pool");
        Self {
            buf: Vec::with_capacity(cap.min(65536)),
            capacity: cap,
            write_pos: 0,
            total_pushed: 0,
            total_full_pushed: 0,
            pool,
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    pub fn total_full_pushed(&self) -> u64 {
        self.total_full_pushed
    }

    pub fn push_vec(&mut self, samples: Vec<SelfPlaySample>) -> usize {
        let added = samples.len();
        for s in samples {
            if s.is_full_search {
                self.total_full_pushed += 1;
            }
            if self.buf.len() < self.capacity {
                self.buf.push(s);
            } else {
                self.buf[self.write_pos] = s;
                self.write_pos = (self.write_pos + 1) % self.capacity;
            }
            self.total_pushed += 1;
        }
        added
    }

    /// Move all completed self-play samples directly from `GumbelBatchPool` into the ring buffer
    /// (zero Python copy!).
    pub fn push_from_pool(&mut self, sp: &mut GumbelBatchPool) -> usize {
        let drained = sp.drain_samples();
        self.push_vec(drained)
    }

    /// Sample `batch_size` uniform random training samples and encode them in parallel.
    pub fn sample_batch(
        &self,
        batch_size: usize,
        seed: u64,
        privileged: bool,
        v18_housing: bool,
        data: &GameData,
    ) -> SampledBatch {
        assert!(!self.buf.is_empty(), "ReplayBuffer is empty");
        let n = self.buf.len();
        let mut rng = GameRng::fast(seed);
        let mut refs: Vec<&SelfPlaySample> = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = rng.randrange(n);
            refs.push(&self.buf[idx]);
        }
        encode_sample_refs(&refs, &self.pool, privileged, v18_housing, data)
    }

    /// Encode up to `max_n` most recently added samples (useful for LIVE out-of-sample calibration).
    pub fn encode_recent(
        &self,
        max_n: usize,
        privileged: bool,
        v18_housing: bool,
        data: &GameData,
    ) -> SampledBatch {
        assert!(!self.buf.is_empty(), "ReplayBuffer is empty");
        let take = max_n.min(self.buf.len());
        let mut refs: Vec<&SelfPlaySample> = Vec::with_capacity(take);
        if self.buf.len() < self.capacity {
            let start = self.buf.len() - take;
            for s in &self.buf[start..] {
                refs.push(s);
            }
        } else {
            for k in 0..take {
                let idx = (self.write_pos + self.capacity - 1 - k) % self.capacity;
                refs.push(&self.buf[idx]);
            }
        }
        encode_sample_refs(&refs, &self.pool, privileged, v18_housing, data)
    }
}
