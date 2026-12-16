//! Multi-core `rayon` Gumbel MCTS Batch Pool (`B = 512..1024` constant-size batches,
//! zero Virtual Loss, GIL-free parallel tree stepping & `v17` encoding).

use crate::endgame::advance_forced;
use crate::gumbel::{GumbelConfig, GumbelResult, GumbelSearch};
use crate::replay::{encode_sample_refs, SampledBatch};
use arknova_core::data::GameData;
use arknova_core::engine;
use arknova_core::ids::MapId;
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, GameState};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatch};
use rayon::prelude::*;

/// Compact completed training sample emitted by self-play (Phase 3 ready!).
#[derive(Clone, Debug)]
pub struct SelfPlaySample {
    pub state: GameState,
    pub options: Vec<ActionKey>,
    pub improved_policy: Vec<f32>,
    pub actor: u8,
    pub is_full_search: bool,
    pub turn_number: u16,
    // Filled when the game finishes:
    pub outcome_win: i8, // +1 win, 0 draw, -1 loss from `actor`'s perspective
    pub vp_margin: i16,  // `my_vp - opp_vp` at game end
    pub my_final_vp: i16,
    pub opp_final_vp: i16,
    pub my_final_cons: i16,
    pub opp_final_cons: i16,
    pub turns_remaining: u16,
    pub my_final_upgrades: u8,
    pub opp_final_upgrades: u8,
    pub my_base_projects: u8,
    pub opp_base_projects: u8,
}

struct PendingSample {
    state: GameState,
    options: Vec<ActionKey>,
    improved_policy: Vec<f32>,
    actor: u8,
    is_full_search: bool,
    turn_number: u16,
}

struct EnvSlot {
    slot_id: usize,
    game_seq: u64,
    state: GameState,
    options: Vec<ActionKey>,
    rng: GameRng,
    search: GumbelSearch,
    pending_samples: Vec<PendingSample>,
    completed_samples: Vec<SelfPlaySample>,
    game_decisions: u32,
    evals: u64,
    decisions: u64,
    games: u64,
}

impl EnvSlot {
    fn new(
        slot_id: usize,
        base_seed: u64,
        cfg: GumbelConfig,
        map_pool: &[MapId],
        data: &GameData,
    ) -> Self {
        let mut rng = GameRng::fast(
            base_seed
                ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ 0xD1B5_4A32_D192_ED03,
        );
        let game_seed = base_seed.wrapping_add((slot_id as u64) * 1_000_003);
        let map_id = map_pool[slot_id % map_pool.len()];
        let mut state = engine::new_game_with_map(game_seed, map_id, data, false);
        let options = advance_forced(&mut state, data);
        let search = GumbelSearch::start(&state, options.clone(), cfg, &mut rng, data);
        Self {
            slot_id,
            game_seq: 1,
            state,
            options,
            rng,
            search,
            pending_samples: Vec::new(),
            completed_samples: Vec::new(),
            game_decisions: 0,
            evals: 0,
            decisions: 0,
            games: 0,
        }
    }

    fn reset_game(&mut self, base_seed: u64, cfg: GumbelConfig, map_pool: &[MapId], data: &GameData) {
        self.game_seq += 1;
        let game_seed = base_seed
            .wrapping_add((self.slot_id as u64) * 1_000_003)
            .wrapping_add(self.game_seq.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let map_id = map_pool[(self.slot_id.wrapping_add(self.game_seq as usize)) % map_pool.len()];
        let mut state = engine::new_game_with_map(game_seed, map_id, data, false);
        let options = advance_forced(&mut state, data);
        self.search = GumbelSearch::start(&state, options.clone(), cfg, &mut self.rng, data);
        self.state = state;
        self.options = options;
        self.pending_samples.clear();
        self.game_decisions = 0;
    }

    fn finish_game_samples(&mut self) {
        if self.pending_samples.is_empty() {
            return;
        }
        let wins = engine::winners(&self.state);
        let scores = self.state.scores.unwrap_or([0, 0]);
        let total_turns = self.state.players[0].turns_taken + self.state.players[1].turns_taken;
        let upg = [
            self.state.players[0].upgraded,
            self.state.players[1].upgraded,
        ];
        let cons = [
            self.state.players[0].conservation as i16,
            self.state.players[1].conservation as i16,
        ];
        let mut base_proj = [0u8; 2];
        for (pi, pl) in self.state.players.iter().enumerate() {
            let mut mask = 0u8;
            for (bi, &bp_cid) in self.state.base_projects.iter().take(3).enumerate() {
                if pl.support_history.iter().any(|(c, _, _)| *c == bp_cid) {
                    mask |= 1u8 << bi;
                }
            }
            base_proj[pi] = mask;
        }

        for ps in self.pending_samples.drain(..) {
            let a = ps.actor as usize;
            let o = 1 - a;
            let outcome_win = if wins.contains(&ps.actor) {
                if wins.len() == 1 {
                    1i8
                } else {
                    0i8
                }
            } else {
                -1i8
            };
            self.completed_samples.push(SelfPlaySample {
                state: ps.state,
                options: ps.options,
                improved_policy: ps.improved_policy,
                actor: ps.actor,
                is_full_search: ps.is_full_search,
                turn_number: ps.turn_number,
                outcome_win,
                vp_margin: (scores[a] - scores[o]) as i16,
                my_final_vp: scores[a] as i16,
                opp_final_vp: scores[o] as i16,
                my_final_cons: cons[a],
                opp_final_cons: cons[o],
                turns_remaining: total_turns.saturating_sub(ps.turn_number),
                my_final_upgrades: upg[a],
                opp_final_upgrades: upg[o],
                my_base_projects: base_proj[a],
                opp_base_projects: base_proj[o],
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_and_advance(
        &mut self,
        logits: &[f32],
        value: f32,
        base_seed: u64,
        cfg: GumbelConfig,
        record_samples: bool,
        keep_fast_prob: f32,
        map_pool: &[MapId],
        data: &GameData,
    ) {
        self.evals += 1;
        self.search.apply_eval(logits, value, data);

        while self.search.is_done() {
            let res: GumbelResult = self.search.take_result().expect("done without result");
            let actor = engine::to_move(&self.state);
            let turn_number = self.state.players[0].turns_taken + self.state.players[1].turns_taken;
            if record_samples {
                let keep = res.is_full_search
                    || (keep_fast_prob > 0.0
                        && ((self.rng.randrange(1 << 20) as f32) / ((1u32 << 20) as f32))
                            < keep_fast_prob);
                if keep {
                    let mut st_c = self.state.clone();
                    st_c.deck.shrink_to_fit();
                    st_c.discard.shrink_to_fit();
                    let mut opts_c = self.options.clone();
                    opts_c.shrink_to_fit();
                    let mut pol_c = res.improved_policy;
                    pol_c.shrink_to_fit();
                    self.pending_samples.push(PendingSample {
                        state: st_c,
                        options: opts_c,
                        improved_policy: pol_c,
                        actor,
                        is_full_search: res.is_full_search,
                        turn_number,
                    });
                }
            }
            let chosen_opt = self.options[res.chosen_idx].clone();
            engine::step_trusted(&mut self.state, &chosen_opt, data);
            self.decisions += 1;
            self.game_decisions += 1;
            let next_opts = advance_forced(&mut self.state, data);
            if self.state.over || next_opts.is_empty() {
                self.games += 1;
                if record_samples {
                    self.finish_game_samples();
                }
                self.reset_game(base_seed, cfg, map_pool, data);
            } else if self.game_decisions >= 2500 {
                // Safety valve: drop stalled infinite-loop game cleanly without corrupting buffer
                self.reset_game(base_seed, cfg, map_pool, data);
            } else {
                self.options = next_opts;
                self.search = GumbelSearch::start(
                    &self.state,
                    self.options.clone(),
                    cfg,
                    &mut self.rng,
                    data,
                );
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct PoolStats {
    pub total_evals: u64,
    pub total_decisions: u64,
    pub total_games: u64,
    pub pending_completed_samples: usize,
}

/// Multi-core concurrent Gumbel MCTS pool keeping GPU batch size strictly constant `B = n_envs`.
pub struct GumbelBatchPool {
    base_seed: u64,
    cfg: GumbelConfig,
    record_samples: bool,
    keep_fast_prob: f32,
    v18_housing: bool,
    map_pool: Vec<MapId>,
    pool: rayon::ThreadPool,
    slots: Vec<EnvSlot>,
    last_counts: Vec<usize>,
}

impl GumbelBatchPool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_envs: usize,
        cfg: GumbelConfig,
        base_seed: u64,
        num_threads: usize,
        record_samples: bool,
        keep_fast_prob: f32,
        v18_housing: bool,
        data: &GameData,
    ) -> Self {
        Self::new_with_maps(
            n_envs,
            cfg,
            base_seed,
            num_threads,
            record_samples,
            keep_fast_prob,
            v18_housing,
            &[MapId::Map0],
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_maps(
        n_envs: usize,
        cfg: GumbelConfig,
        base_seed: u64,
        num_threads: usize,
        record_samples: bool,
        keep_fast_prob: f32,
        v18_housing: bool,
        map_pool: &[MapId],
        data: &GameData,
    ) -> Self {
        let maps: Vec<MapId> = if map_pool.is_empty() {
            vec![MapId::Map0]
        } else {
            map_pool.to_vec()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
            .expect("failed to build rayon threadpool");
        let slots: Vec<EnvSlot> = pool.install(|| {
            (0..n_envs)
                .into_par_iter()
                .map(|sid| EnvSlot::new(sid, base_seed, cfg, &maps, data))
                .collect()
        });
        Self {
            base_seed,
            cfg,
            record_samples,
            keep_fast_prob: keep_fast_prob.clamp(0.0, 1.0),
            v18_housing,
            map_pool: maps,
            pool,
            slots,
            last_counts: vec![0; n_envs],
        }
    }

    pub fn n_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn set_record_samples(&mut self, on: bool) {
        self.record_samples = on;
    }

    /// Encode all `n_envs` pending leaves in parallel into a single zero-copy `EncodedBatch`.
    pub fn collect_batch(&mut self, data: &GameData) -> EncodedBatch {
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: self.cfg.use_privileged_value,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.v18_housing,
        };
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(self.slots.len());
        self.last_counts.clear();
        for slot in &self.slots {
            let (st, opts) = slot
                .search
                .pending_eval()
                .expect("every slot must have a pending eval");
            items.push((st, opts));
            self.last_counts.push(opts.len());
        }
        self.pool.install(|| encode_batch(&items, enc_cfg, data))
    }

    /// Scatter GPU `(logits, values)` across all `n_envs` slots and step their trees in parallel!
    pub fn submit_evals(&mut self, logits: &[f32], values: &[f32], data: &GameData) {
        debug_assert_eq!(values.len(), self.slots.len());
        let mut offsets = Vec::with_capacity(self.slots.len());
        let mut off = 0usize;
        for &c in &self.last_counts {
            offsets.push((off, c));
            off += c;
        }
        debug_assert_eq!(off, logits.len());

        let base_seed = self.base_seed;
        let cfg = self.cfg;
        let rec = self.record_samples;
        let kfp = self.keep_fast_prob;
        let maps = &self.map_pool;
        self.pool.install(|| {
            self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
                let (start, cnt) = offsets[i];
                slot.apply_and_advance(
                    &logits[start..start + cnt],
                    values[i],
                    base_seed,
                    cfg,
                    rec,
                    kfp,
                    maps,
                    data,
                );
            });
        });
    }

    /// Drain all completed self-play training samples produced since last drain.
    pub fn drain_samples(&mut self) -> Vec<SelfPlaySample> {
        let mut out = Vec::new();
        for slot in &mut self.slots {
            if !slot.completed_samples.is_empty() {
                out.append(&mut slot.completed_samples);
            }
        }
        out
    }

    /// Drain and encode completed self-play samples reusing `self.pool` (zero ephemeral threadpool spawn!).
    pub fn encode_drained_samples(
        &mut self,
        privileged: bool,
        v18_housing: bool,
        data: &GameData,
    ) -> Option<SampledBatch> {
        let drained = self.drain_samples();
        if drained.is_empty() {
            return None;
        }
        let refs: Vec<&SelfPlaySample> = drained.iter().collect();
        Some(encode_sample_refs(
            &refs,
            &self.pool,
            privileged,
            v18_housing,
            data,
        ))
    }

    pub fn stats(&self) -> PoolStats {
        let mut st = PoolStats::default();
        for s in &self.slots {
            st.total_evals += s.evals;
            st.total_decisions += s.decisions;
            st.total_games += s.games;
            st.pending_completed_samples += s.completed_samples.len();
        }
        st
    }
}
