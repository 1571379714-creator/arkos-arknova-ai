//! Pure-Rust batched Head-to-Head Evaluation Runner (`N=100` symmetric paired deals = 200 games)
//! supporting Greedy or Gumbel MCTS for both Model A (id=0) and Model B (id=1), plus full
//! behavioral health audit statistics (enclosure sizes 1..5, upgrades, buildings, sponsors, VP).

use crate::endgame::advance_forced;
use crate::gumbel::{GumbelConfig, GumbelSearch};
use arknova_core::data::GameData;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, GameState};
use arknova_encode::v17::{encode_batch_v20, EncodeConfig, EncodedBatchV20};
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct AuditSeatStats {
    pub score: i32,
    pub turns: u16,
    pub final_appeal: i32,
    pub final_cons: i32,
    pub upgrades_mask: u8,
    pub enclosure_sizes: [u16; 5], // counts of standard enclosures of size 1..=5
    pub pavilion_cnt: u16,
    pub kiosk_cnt: u16,
    pub special_bldg_cnt: u16, // petting zoo, reptile, aviary, small/large aquarium
    pub animals_played: u16,
    pub sponsors_played: u16,
    pub projects_supported: u16,
    // Plan-A Early-Rhythm Audit (eval-only; 0 in PPO training)
    pub first_proj_turn: u16,
    pub first_upg_turn: u16,
    pub turn10_appeal: i16,
    pub turn10_cons: i16,
    pub break2_turn: u16,
    pub break2_appeal: i16,
    pub break2_cons: i16,
}

#[derive(Clone, Debug)]
pub struct H2HGameResult {
    pub seed: u64,
    pub seat_a: u8,
    pub map_id: MapId,
    pub seat_maps: [MapId; 2],
    pub scores: [i32; 2],
    pub winners: Vec<u8>,
    pub decisions: u32,
    pub truncated: bool,
    pub seats: [AuditSeatStats; 2],
}

#[derive(Copy, Clone, Debug, Default)]
struct SeatRhythm {
    first_proj_turn: u16,
    first_upg_turn: u16,
    turn10_done: bool,
    turn10_appeal: i16,
    turn10_cons: i16,
    break2_done: bool,
    break2_turn: u16,
    break2_appeal: i16,
    break2_cons: i16,
}

fn collect_audit_seat(
    state: &GameState,
    seat: usize,
    rhythm: &SeatRhythm,
    data: &GameData,
) -> AuditSeatStats {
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
        first_proj_turn: rhythm.first_proj_turn,
        first_upg_turn: rhythm.first_upg_turn,
        turn10_appeal: if rhythm.turn10_done {
            rhythm.turn10_appeal
        } else {
            pl.appeal as i16
        },
        turn10_cons: if rhythm.turn10_done {
            rhythm.turn10_cons
        } else {
            pl.conservation as i16
        },
        break2_turn: if rhythm.break2_done {
            rhythm.break2_turn
        } else {
            pl.turns_taken
        },
        break2_appeal: if rhythm.break2_done {
            rhythm.break2_appeal
        } else {
            pl.appeal as i16
        },
        break2_cons: if rhythm.break2_done {
            rhythm.break2_cons
        } else {
            pl.conservation as i16
        },
    }
}

const MAX_EVAL_DECISIONS: u32 = 2500;

#[derive(Copy, Clone, Debug)]
pub enum AgentSpec {
    Greedy {
        v18_housing: bool,
        enc_v20: bool,
        collect_history: bool,
    },
    Gumbel {
        strategic_sims: u32,
        build_sims: u32,
        sub_sims: u32,
        num_worlds: usize,
        c_scale: f32,
        q_rescale_floor: f32,
        privileged_value: bool,
        v18_housing: bool,
        enc_v20: bool,
        collect_history: bool,
    },
}

impl AgentSpec {
    #[inline]
    pub const fn collect_history(self) -> bool {
        match self {
            Self::Greedy { collect_history, .. } | Self::Gumbel { collect_history, .. } => {
                collect_history
            }
        }
    }

    #[inline]
    pub const fn enc_v20(self) -> bool {
        match self {
            Self::Greedy { enc_v20, .. } | Self::Gumbel { enc_v20, .. } => enc_v20,
        }
    }
}

enum SlotMode {
    GreedyWait {
        model_id: u8,
        opts: Vec<ActionKey>,
    },
    GumbelWait {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<GumbelSearch>,
    },
    Finished,
}

fn advance_forced_with_history(
    state: &mut GameState,
    history: &mut PublicHistoryTracker,
    data: &GameData,
) -> Vec<ActionKey> {
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.len() > 1 || opts.is_empty() {
            return opts;
        }
        let actor = engine::to_move(state);
        let snap = PublicPreSnap::capture(state, actor);
        engine::step_trusted(state, &opts[0], data);
        history.record_public_action_snap(actor, &snap, &opts[0], state, data);
    }
    Vec::new()
}

struct H2HSlot {
    seed: u64,
    seat_a: u8,
    state: GameState,
    history: PublicHistoryTracker,
    rng: GameRng,
    decisions: u32,
    last_break_pos: i32,
    breaks_seen: u16,
    rhythm: [SeatRhythm; 2],
    mode: SlotMode,
}

impl H2HSlot {
    fn update_rhythm(&mut self) {
        if self.state.break_pos < self.last_break_pos {
            self.breaks_seen = self.breaks_seen.saturating_add(1);
        }
        self.last_break_pos = self.state.break_pos;
        for seat in 0..2 {
            let pl = &self.state.players[seat];
            let r = &mut self.rhythm[seat];
            if r.first_proj_turn == 0 && !pl.support_history.is_empty() {
                r.first_proj_turn = pl.turns_taken.max(1);
            }
            if r.first_upg_turn == 0 && pl.upgraded != 0 {
                r.first_upg_turn = pl.turns_taken.max(1);
            }
            if !r.turn10_done && pl.turns_taken >= 10 {
                r.turn10_done = true;
                r.turn10_appeal = pl.appeal as i16;
                r.turn10_cons = pl.conservation as i16;
            }
            if !r.break2_done && self.breaks_seen >= 2 {
                r.break2_done = true;
                r.break2_turn = pl.turns_taken;
                r.break2_appeal = pl.appeal as i16;
                r.break2_cons = pl.conservation as i16;
            }
        }
    }

    fn setup_next_decision(&mut self, specs: [AgentSpec; 2], track_history: bool, data: &GameData) {
        self.update_rhythm();
        if self.decisions >= MAX_EVAL_DECISIONS {
            self.mode = SlotMode::Finished;
            return;
        }
        let opts = if track_history {
            advance_forced_with_history(&mut self.state, &mut self.history, data)
        } else {
            advance_forced(&mut self.state, data)
        };
        self.update_rhythm();
        if self.state.over || opts.is_empty() {
            self.mode = SlotMode::Finished;
            return;
        }
        let actor = engine::to_move(&self.state);
        let model_id: u8 = if actor == self.seat_a { 0 } else { 1 };
        match specs[model_id as usize] {
            AgentSpec::Greedy { .. } => {
                self.mode = SlotMode::GreedyWait { model_id, opts };
            }
            AgentSpec::Gumbel {
                strategic_sims,
                build_sims,
                sub_sims,
                num_worlds,
                c_scale,
                q_rescale_floor,
                privileged_value,
                ..
            } => {
                let cfg = GumbelConfig {
                    full_sims_strategic: strategic_sims,
                    fast_sims_strategic: strategic_sims,
                    full_sims_build: build_sims,
                    sub_sims,
                    fast_sims_sub: sub_sims,
                    full_search_prob: 1.0,
                    add_gumbel_noise: false,
                    c_scale,
                    q_rescale_floor,
                    use_privileged_value: privileged_value,
                    num_worlds: num_worlds.max(1),
                    ..GumbelConfig::default()
                };
                let mut search =
                    GumbelSearch::start(&self.state, opts.clone(), cfg, &mut self.rng, data);
                if track_history {
                    search.set_root_history(self.history.clone());
                }
                self.mode = SlotMode::GumbelWait {
                    model_id,
                    opts,
                    search: Box::new(search),
                };
            }
        }
    }
}

/// Concurrent batched evaluator for `N` games pitting Model 0 (`seat_a`) against Model 1 (`1 - seat_a`).
pub struct HeadToHeadRunner {
    specs: [AgentSpec; 2],
    track_history: bool,
    slots: Vec<H2HSlot>,
    pool: rayon::ThreadPool,
    max_batch_size: usize,
    pending_model: Option<u8>,
    pending_targets: Vec<(usize, Option<usize>)>, // (slot_idx, Some(world_idx) for Gumbel or None for Greedy)
    pending_counts: Vec<usize>,
}

impl HeadToHeadRunner {
    pub fn new(
        games: &[(u64, u8)], // (deal_seed, seat_of_model_0)
        spec_a: AgentSpec,
        spec_b: AgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        Self::new_with_maps(
            games,
            &[MapId::Map0],
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            use_py_rng,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_maps(
        games: &[(u64, u8)], // (deal_seed, seat_of_model_0)
        map_pool: &[MapId],
        spec_a: AgentSpec,
        spec_b: AgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        Self::new_with_seat_map_pools(
            games,
            map_pool,
            &[],
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            use_py_rng,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_seat_map_pools(
        games: &[(u64, u8)], // (deal_seed, seat_of_model_0)
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: AgentSpec,
        spec_b: AgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        let a_maps: &[MapId] = if a_map_pool.is_empty() {
            &[MapId::Map0]
        } else {
            a_map_pool
        };
        // Assign identical (a_map, b_map) to all games sharing the same deal seed (paired deals),
        // placing a_map on seat_a and b_map on 1-seat_a when b_map_pool is non-empty!
        let mut seed_to_idx: HashMap<u64, usize> = HashMap::new();
        let game_pair_maps: Vec<(MapId, MapId)> = games
            .iter()
            .map(|&(seed, _)| {
                let next_idx = seed_to_idx.len();
                let idx = *seed_to_idx.entry(seed).or_insert(next_idx);
                let am = a_maps[idx % a_maps.len()];
                let bm = if b_map_pool.is_empty() {
                    am
                } else {
                    b_map_pool[idx % b_map_pool.len()]
                };
                (am, bm)
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
            .expect("failed to build h2h rayon pool");
        let specs = [spec_a, spec_b];
        let track_history = spec_a.collect_history() || spec_b.collect_history();
        let slots: Vec<H2HSlot> = pool.install(|| {
            games
                .par_iter()
                .enumerate()
                .map(|(gi, &(seed, seat_a))| {
                    let (am, bm) = game_pair_maps[gi];
                    let seat_maps = if seat_a == 0 { [am, bm] } else { [bm, am] };
                    let state = engine::new_game_with_seat_maps(seed, seat_maps, data, use_py_rng);
                    let rng = GameRng::fast(
                        det_base_seed
                            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ ((gi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    );
                    let init_bp = state.break_pos;
                    let mut sl = H2HSlot {
                        seed,
                        seat_a,
                        state,
                        history: PublicHistoryTracker::new(),
                        rng,
                        decisions: 0,
                        last_break_pos: init_bp,
                        breaks_seen: 0,
                        rhythm: [SeatRhythm::default(); 2],
                        mode: SlotMode::Finished,
                    };
                    sl.setup_next_decision(specs, track_history, data);
                    sl
                })
                .collect()
        });
        Self {
            specs,
            track_history,
            slots,
            pool,
            max_batch_size: 256,
            pending_model: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.mode, SlotMode::Finished))
    }

    /// Returns `Some((model_id, encoded_batch_v20, optional_pub_history))` for whichever model currently has the larger queue.
    pub fn next_batch(&mut self, data: &GameData) -> Option<(u8, EncodedBatchV20, Option<Vec<f32>>)> {
        assert!(
            self.pending_model.is_none(),
            "must call submit_evals before next_batch"
        );
        let mut q0 = Vec::new();
        let mut q1 = Vec::new();
        for (i, sl) in self.slots.iter().enumerate() {
            match &sl.mode {
                SlotMode::GreedyWait { model_id, .. } | SlotMode::GumbelWait { model_id, .. } => {
                    if *model_id == 0 {
                        q0.push(i);
                    } else {
                        q1.push(i);
                    }
                }
                SlotMode::Finished => {}
            }
        }
        if q0.is_empty() && q1.is_empty() {
            return None;
        }
        let (model_id, chosen) = if q0.len() >= q1.len() {
            (0u8, q0)
        } else {
            (1u8, q1)
        };

        let (privileged, v18_housing, enc_v20, collect_history) = match self.specs[model_id as usize] {
            AgentSpec::Greedy {
                v18_housing,
                enc_v20,
                collect_history,
            } => (false, v18_housing || enc_v20, enc_v20, collect_history),
            AgentSpec::Gumbel {
                privileged_value,
                v18_housing,
                enc_v20,
                collect_history,
                ..
            } => (privileged_value, v18_housing || enc_v20, enc_v20, collect_history),
        };
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing,
        };

        let cap = self.max_batch_size.max(1);
        let mut items: Vec<(&GameState, &[ActionKey])> =
            Vec::with_capacity(cap.min(chosen.len() * 8));
        let mut item_histories: Vec<&PublicHistoryTracker> =
            Vec::with_capacity(cap.min(chosen.len() * 8));
        let mut targets: Vec<(usize, Option<usize>)> =
            Vec::with_capacity(cap.min(chosen.len() * 8));
        let mut counts: Vec<usize> = Vec::with_capacity(cap.min(chosen.len() * 8));
        for &si in &chosen {
            match &self.slots[si].mode {
                SlotMode::GreedyWait { opts, .. } => {
                    if !items.is_empty() && items.len() >= cap {
                        break;
                    }
                    items.push((&self.slots[si].state, opts.as_slice()));
                    item_histories.push(&self.slots[si].history);
                    targets.push((si, None));
                    counts.push(opts.len());
                }
                SlotMode::GumbelWait { search, .. } => {
                    let pe = search.pending_evals_with_history();
                    debug_assert!(!pe.is_empty(), "gumbel slot must have pending evals");
                    if !items.is_empty() && items.len() + pe.len() > cap {
                        break;
                    }
                    for (wi, st, opts, opt_hist) in pe {
                        items.push((st, opts));
                        item_histories.push(opt_hist.unwrap_or(&self.slots[si].history));
                        targets.push((si, Some(wi)));
                        counts.push(opts.len());
                    }
                }
                SlotMode::Finished => unreachable!(),
            }
        }
        let batch = self.pool.install(|| encode_batch_v20(&items, enc_cfg, enc_v20, data));
        let pub_history = if collect_history {
            let mut ph = Vec::with_capacity(items.len() * PUB_HISTORY_DIM);
            for (&(st, _), hist) in items.iter().zip(item_histories.iter()) {
                let mut row = [0.0f32; PUB_HISTORY_DIM];
                hist.encode_for_actor(engine::to_move(st), st, &mut row);
                ph.extend_from_slice(&row);
            }
            Some(ph)
        } else {
            None
        };
        self.pending_model = Some(model_id);
        self.pending_targets = targets;
        self.pending_counts = counts;
        Some((model_id, batch, pub_history))
    }

    pub fn submit_evals(&mut self, logits: &[f32], values: &[f32], data: &GameData) {
        let _model_id = self
            .pending_model
            .take()
            .expect("submit_evals without pending batch");
        let targets = std::mem::take(&mut self.pending_targets);
        let counts = std::mem::take(&mut self.pending_counts);
        debug_assert_eq!(values.len(), targets.len());

        let mut offsets = Vec::with_capacity(targets.len());
        let mut off = 0usize;
        for &c in &counts {
            offsets.push((off, c));
            off += c;
        }
        debug_assert_eq!(off, logits.len());

        let specs = self.specs;
        let track_history = self.track_history;
        let mut slot_evals: Vec<Vec<(Option<usize>, usize)>> = vec![Vec::new(); self.slots.len()];
        for (pos, &(si, wi)) in targets.iter().enumerate() {
            slot_evals[si].push((wi, pos));
        }
        self.pool.install(|| {
            self.slots.par_iter_mut().enumerate().for_each(|(si, sl)| {
                if slot_evals[si].is_empty() {
                    return;
                }
                match &mut sl.mode {
                    SlotMode::GreedyWait { opts, .. } => {
                        let (_, pos) = slot_evals[si][0];
                        let (start, cnt) = offsets[pos];
                        let sl_logits = &logits[start..start + cnt];
                        let best = (0..cnt)
                            .max_by(|&a, &b| {
                                sl_logits[a]
                                    .total_cmp(&sl_logits[b])
                                    .then_with(|| b.cmp(&a))
                            })
                            .unwrap_or(0);
                        let chosen_opt = opts[best].clone();
                        if track_history {
                            let actor = engine::to_move(&sl.state);
                            let snap = PublicPreSnap::capture(&sl.state, actor);
                            engine::step_trusted(&mut sl.state, &chosen_opt, data);
                            sl.history.record_public_action_snap(actor, &snap, &chosen_opt, &sl.state, data);
                        } else {
                            engine::step_trusted(&mut sl.state, &chosen_opt, data);
                        }
                        sl.decisions += 1;
                        sl.setup_next_decision(specs, track_history, data);
                    }
                    SlotMode::GumbelWait { opts, search, .. } => {
                        for &(wi_opt, pos) in &slot_evals[si] {
                            let (start, cnt) = offsets[pos];
                            let sl_logits = &logits[start..start + cnt];
                            let sl_val = values[pos];
                            search.apply_eval_world(wi_opt.unwrap_or(0), sl_logits, sl_val, data);
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("done without result");
                            let chosen_opt = opts[res.chosen_idx].clone();
                            if track_history {
                                let actor = engine::to_move(&sl.state);
                                let snap = PublicPreSnap::capture(&sl.state, actor);
                                engine::step_trusted(&mut sl.state, &chosen_opt, data);
                                sl.history.record_public_action_snap(actor, &snap, &chosen_opt, &sl.state, data);
                            } else {
                                engine::step_trusted(&mut sl.state, &chosen_opt, data);
                            }
                            sl.decisions += 1;
                            sl.setup_next_decision(specs, track_history, data);
                        }
                    }
                    SlotMode::Finished => unreachable!(),
                }
            });
        });
    }

    pub fn results(&self, data: &GameData) -> Vec<H2HGameResult> {
        self.slots
            .iter()
            .map(|sl| {
                let scores = sl.state.scores.unwrap_or_else(|| {
                    [
                        sl.state.players[0].victory_points(),
                        sl.state.players[1].victory_points(),
                    ]
                });
                let truncated = !sl.state.over;
                let winners = if truncated {
                    Vec::new()
                } else {
                    engine::winners(&sl.state).to_vec()
                };
                H2HGameResult {
                    seed: sl.seed,
                    seat_a: sl.seat_a,
                    map_id: sl.state.map_id_for(sl.seat_a),
                    seat_maps: sl.state.seat_maps,
                    scores,
                    winners,
                    decisions: sl.decisions,
                    truncated,
                    seats: [
                        collect_audit_seat(&sl.state, 0, &sl.rhythm[0], data),
                        collect_audit_seat(&sl.state, 1, &sl.rhythm[1], data),
                    ],
                }
            })
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;

    #[test]
    fn h2h_truncated_sets_flag_and_never_fabricates_winner() {
        let gd = game_data();
        let spec = AgentSpec::Greedy {
            v18_housing: false,
            enc_v20: false,
            collect_history: false,
        };
        let mut runner = HeadToHeadRunner::new(&[(777, 0), (778, 1)], spec, spec, 42, 2, false, gd);
        // Force slot 0 to stop unfinished (simulating MAX_EVAL_DECISIONS truncation)
        runner.slots[0].decisions = MAX_EVAL_DECISIONS;
        runner.slots[0].mode = SlotMode::Finished;
        // Play slot 1 to natural completion with deterministic pseudo-random logits
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        while !runner.is_done() {
            let Some((_, batch, _)) = runner.next_batch(gd) else {
                break;
            };
            let mut logits = Vec::with_capacity(batch.base.total_options);
            for _ in 0..batch.base.total_options {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                logits.push(((rng & 0xFFFF) as f32) / 65535.0);
            }
            let values = vec![0.0f32; batch.base.batch_size];
            runner.submit_evals(&logits, &values, gd);
        }
        let res = runner.results(gd);
        assert_eq!(res.len(), 2);
        assert!(
            res[0].truncated,
            "unfinished slot must report truncated=true"
        );
        assert!(
            res[0].winners.is_empty(),
            "truncated slot must emit empty winners, never fabricated partial-VP winner"
        );
        assert!(
            !res[1].truncated,
            "completed slot must report truncated=false"
        );
        assert!(
            !res[1].winners.is_empty(),
            "completed slot must report official winners"
        );
        // Verify Plan-A early-rhythm audit populated sane non-negative fields on completed game
        for s in &res[1].seats {
            assert!(s.break2_turn <= s.turns);
            if s.projects_supported > 0 {
                assert!(s.first_proj_turn >= 1 && s.first_proj_turn <= s.turns.max(1));
            }
            if s.upgrades_mask != 0 {
                assert!(s.first_upg_turn >= 1 && s.first_upg_turn <= s.turns.max(1));
            }
        }
    }

    #[test]
    fn h2h_mixed_v20_with_history_vs_legacy_v18() {
        use arknova_encode::vocab as EV;
        let gd = game_data();
        let spec_v20 = AgentSpec::Greedy {
            v18_housing: true,
            enc_v20: true,
            collect_history: true,
        };
        let spec_v18 = AgentSpec::Greedy {
            v18_housing: true,
            enc_v20: false,
            collect_history: false,
        };
        let mut runner = HeadToHeadRunner::new(
            &[(20269901, 0), (20269901, 1)],
            spec_v20,
            spec_v18,
            777,
            2,
            false,
            gd,
        );
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut saw_m0 = false;
        let mut saw_m1 = false;
        let mut saw_nonzero_hist = false;
        let mut saw_nonzero_v20 = false;
        let mut steps = 0usize;
        while !runner.is_done() && steps < 400 {
            let Some((mid, batch, pub_hist)) = runner.next_batch(gd) else {
                break;
            };
            steps += 1;
            let b = batch.base.batch_size;
            let m = batch.base.total_options;
            if mid == 0 {
                saw_m0 = true;
                assert!(batch.enc_v20);
                assert_eq!(batch.base.set_extras.len(), b * EV::N_SET_SLOTS_2P * EV::SET_EXTRA_V20);
                assert_eq!(batch.base.maps_dyn.len(), b * 2 * EV::N_CELLS * EV::MAP_DYN_V20);
                assert_eq!(batch.base.option_numbers.len(), m * EV::OPT_NUMBERS_V20);
                assert_eq!(batch.v20_global.len(), b * EV::V20_GLOBAL_DIM);
                let ph = pub_hist.as_ref().expect("model 0 must emit pub_history");
                assert_eq!(ph.len(), b * PUB_HISTORY_DIM);
                if ph.iter().any(|&x| x != 0.0) {
                    saw_nonzero_hist = true;
                }
                if batch.v20_global.iter().any(|&x| x != 0.0) {
                    saw_nonzero_v20 = true;
                }
            } else {
                saw_m1 = true;
                assert!(!batch.enc_v20);
                assert!(batch.v20_global.is_empty());
                assert!(pub_hist.is_none());
                assert_eq!(batch.base.set_extras.len(), b * EV::N_SET_SLOTS_2P * EV::SET_EXTRA_V18);
                assert_eq!(batch.base.maps_dyn.len(), b * 2 * EV::N_CELLS * EV::CELL_FEATURES_V18);
                assert_eq!(batch.base.option_numbers.len(), m * EV::OPTION_NUMBERS);
            }
            let mut logits = Vec::with_capacity(m);
            for _ in 0..m {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                logits.push(((rng & 0xFFFF) as f32) / 65535.0);
            }
            runner.submit_evals(&logits, &vec![0.0f32; b], gd);
        }
        assert!(saw_m0 && saw_m1);
        assert!(saw_nonzero_hist, "H2H v20 side must populate non-zero pub_history");
        assert!(saw_nonzero_v20, "H2H v20 side must populate non-zero v20_global");
    }

    #[test]
    fn eval_match_gumbel_advances_pub_history_dynamically_in_tree() {
        let gd = game_data();
        let spec_gumbel = AgentSpec::Gumbel {
            strategic_sims: 8,
            build_sims: 4,
            sub_sims: 4,
            num_worlds: 2,
            c_scale: 0.1,
            q_rescale_floor: 0.25,
            privileged_value: false,
            v18_housing: true,
            enc_v20: true,
            collect_history: true,
        };
        let spec_greedy = AgentSpec::Greedy {
            v18_housing: true,
            enc_v20: false,
            collect_history: false,
        };
        let mut runner = HeadToHeadRunner::new(
            &[(20269911, 0)],
            spec_gumbel,
            spec_greedy,
            888,
            1,
            false,
            gd,
        );
        let mut saw_dynamic_leaf_hist = false;
        for _ in 0..300 {
            let Some((mid, batch, pub_hist)) = runner.next_batch(gd) else {
                break;
            };
            if mid == 0 {
                let ph = pub_hist.as_ref().expect("gumbel v20 must emit pub_history");
                if let SlotMode::GumbelWait { ref search, .. } = runner.slots[0].mode {
                    let pe = search.pending_evals_with_history();
                    for (idx, (_, st, _, opt_h)) in pe.iter().enumerate() {
                        if let Some(lh) = opt_h {
                            let mut root_row = [0.0f32; PUB_HISTORY_DIM];
                            runner.slots[0]
                                .history
                                .encode_for_actor(engine::to_move(st), st, &mut root_row);
                            let mut leaf_row = [0.0f32; PUB_HISTORY_DIM];
                            lh.encode_for_actor(engine::to_move(st), st, &mut leaf_row);
                            let batch_row = &ph[idx * PUB_HISTORY_DIM..(idx + 1) * PUB_HISTORY_DIM];
                            assert_eq!(batch_row, &leaf_row[..]);
                            if leaf_row != root_row {
                                saw_dynamic_leaf_hist = true;
                            }
                        }
                    }
                }
            }
            let logits = vec![0.0f32; batch.base.total_options];
            let values = vec![0.0f32; batch.base.batch_size];
            runner.submit_evals(&logits, &values, gd);
            if saw_dynamic_leaf_hist {
                break;
            }
        }
        assert!(
            saw_dynamic_leaf_hist,
            "Gumbel tree leaves in eval_match MUST advance PublicHistoryTracker beyond root history (RT-84)"
        );
    }
}
