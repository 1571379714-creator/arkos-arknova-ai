//! Track #3 (`Vrank-M4`) Zero-Circularity Dual-Horizon Post-Leaf CRN Collector & Continuation Runner.
//!
//! Architecture (`TRACK3_VRANK_M4_SPEC.md v2`):
//! 1. `PostLeafCollectorRunner`: wraps `MacroH2HRunner` with close distinct-root sibling pair
//!    capture enabled (`|ΔQ| <= 0.14` or `t_CRN < 2.5`, turn-stratified subsample `p=0.25`, cap
//!    `16/game`), yielding unbiased root decisions with sanitized `public_hand` & `PublicKnowledgeTracker`.
//! 2. `PostLeafContinuationRunner`: for each captured close decision, spawns `K_pair` **fresh**
//!    independent CRN worlds via `constrained_determinize_v2_with_belief` (0-bit Zero-Leak & ZERO
//!    trigger-world Winner's Curse!), applies `(cand_a, cand_b)` (with `debug_assert!` + release
//!    `sub_opt_mismatch` guard), rolls BOTH siblings lockstep with frozen `M4 3B` greedy policy
//!    (`PolicyOnly`, packed `B=2048`) capturing BOTH:
//!      - `snap_horizon = 8` (`45%` `Gen4_Titan` `traj_val_turn=8` weight), AND
//!      - `snap_horizon = H ∈ {14, 16}` (`55%` leaf horizon weight)
//!        along the exact same rollout to exact `state.over == true` (ZERO value bootstrapping!).
//! 3. Computes Iron Law #4 `leaf_sign ∈ {+1, -1}` AND the exact **Canonical 12-Target Schema**
//!    shared identically with Track #4 (`[next_break_inc_{me,op}/25, rem_total_inc_{me,op}/75,
//!    rem_breaks/4, rem_turns/40, fut_appeal_delta_{me,op}/45, fut_cons_delta_{me,op}/18,
//!    fut_vp_delta_{me,op}/50]`), automatically zeroing targets `0..5` after the final break!

use crate::endgame::{advance_forced, total_turns};
use crate::eval_match::H2HGameResult;
use crate::macro_search::{
    CapturedClosePair, MacroBatchKind, MacroConfig, MacroH2HRunner, MacroTelemetry,
    PackedMacroMeta, UnifiedAgentSpec,
};
use crate::ppo_env::PpoError;
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::MapId;
use arknova_core::public_events::{self, PublicEvent};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{encode_batch_packed_into, EncodeConfig, PackedOptionBuffers, PackedStateBuffers};
use arknova_encode::vocab as EV;
use rayon::prelude::*;

/// Canonical 12-target divisors locked identically across Track #3 (`Vrank-M4`) and Track #4.
pub const AUX12_DIVISORS: [f32; 12] = [
    25.0, // 0: next_break_inc_me
    25.0, // 1: next_break_inc_op
    75.0, // 2: rem_total_inc_me
    75.0, // 3: rem_total_inc_op
    4.0,  // 4: rem_breaks
    40.0, // 5: rem_turns
    45.0, // 6: fut_appeal_delta_me
    45.0, // 7: fut_appeal_delta_op
    18.0, // 8: fut_cons_delta_me
    18.0, // 9: fut_cons_delta_op
    50.0, // 10: fut_vp_delta_me
    50.0, // 11: fut_vp_delta_op
];

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn frame_kind_to_u8(kind: &str) -> u8 {
    match kind {
        "turn" => 0,
        "act_build" => 1,
        "act_animals" => 2,
        "act_association" => 3,
        "act_sponsors" => 4,
        "act_cards" => 5,
        "setup_keep" => 6,
        "action_draft" => 7,
        "free_build" => 8,
        "discard_hand" => 9,
        "conservation_tile" => 10,
        "take_card" => 11,
        "upgrade" => 12,
        "upgrade_or_worker" => 13,
        _ => 15,
    }
}

/// Wrapper around `MacroH2HRunner` configured for Track #3 close-pair collection.
pub struct PostLeafCollectorRunner {
    inner: MacroH2HRunner,
}

impl PostLeafCollectorRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        mut spec_a: UnifiedAgentSpec,
        mut spec_b: UnifiedAgentSpec,
        capture_delta_q_thresh: f32,
        capture_t_thresh: f32,
        capture_sample_prob: f32,
        capture_max_per_game: usize,
        capture_both_seats: bool,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        let enable_capture = |mc: &mut MacroConfig| {
            mc.capture_close_pairs = true;
            mc.capture_delta_q_thresh = capture_delta_q_thresh;
            mc.capture_t_thresh = capture_t_thresh;
            mc.capture_sample_prob = capture_sample_prob;
            mc.capture_max_per_game = capture_max_per_game;
        };
        if let UnifiedAgentSpec::Macro(ref mut mc) = spec_a {
            enable_capture(mc);
        }
        if capture_both_seats {
            if let UnifiedAgentSpec::Macro(ref mut mc) = spec_b {
                enable_capture(mc);
            }
        }
        let inner = MacroH2HRunner::new_with_seat_map_pools(
            games,
            a_map_pool,
            b_map_pool,
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            max_batch_size,
            use_py_rng,
            data,
        );
        Self { inner }
    }

    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    pub fn peek_next_batch(&self) -> Option<(u8, MacroBatchKind, bool)> {
        self.inner.peek_next_batch()
    }

    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedMacroMeta>, PpoError> {
        self.inner.next_batch_into(state_bufs, opt_bufs, data)
    }

    pub fn submit_evals(&mut self, logits: &[f32], values: &[f32], data: &GameData) {
        self.inner.submit_evals(logits, values, data);
    }

    pub fn results(&self, data: &GameData) -> Vec<H2HGameResult> {
        self.inner.results(data)
    }

    pub fn telemetry(&self) -> MacroTelemetry {
        self.inner.telemetry()
    }

    pub fn take_captured_pairs(&mut self) -> Vec<CapturedClosePair> {
        self.inner.take_captured_pairs()
    }
}

/// Configuration for `PostLeafContinuationRunner`.
#[derive(Copy, Clone, Debug)]
pub struct PostLeafContinuationConfig {
    pub k_pair: usize,
    pub mid_horizon_turns: i32,
    pub max_steps_p1: u32,
    pub max_steps_p2: u32,
    pub max_batch_size: usize,
    pub num_threads: usize,
    pub v18_housing: bool,
    pub term_mgn_w: f32,
    pub belief_final_beta: f32,
}

impl Default for PostLeafContinuationConfig {
    fn default() -> Self {
        Self {
            k_pair: 4,
            mid_horizon_turns: 8,
            max_steps_p1: 300,
            max_steps_p2: 1000,
            max_batch_size: 2048,
            num_threads: 6,
            v18_housing: true,
            term_mgn_w: 0.15,
            belief_final_beta: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct PostLeafStats {
    pub decisions_input: usize,
    pub worlds_spawned: usize,
    pub sub_opt_mismatch: usize,
    pub truncated_worlds: usize,
    pub dropped_both_terminal: usize,
    pub kept_pairs: usize,
    pub kept_pairs_mid: usize,
    pub kept_pairs_leaf: usize,
    pub total_policy_steps: u64,
}

struct LeafSnapshot {
    state: GameState,
    is_terminal: bool,
    leaf_actor: u8,
    leaf_sign: i8,
    break_log_idx: usize,
    appeal_0: [i32; 2],
    cons_0: [i32; 2],
    vp_0: [i32; 2],
    turns_0: u16,
}

struct TrajSide {
    state: GameState,
    opts: Vec<ActionKey>,
    steps: u32,
    done: bool,
    truncated: bool,
    pre_break_money: Option<[i32; 2]>,
    breaks_log: Vec<[f32; 2]>,
    snap_mid: Option<LeafSnapshot>,
    snap_leaf: Option<LeafSnapshot>,
}

impl TrajSide {
    fn observe_events(&mut self, evs: &[PublicEvent]) {
        for ev in evs {
            match *ev {
                PublicEvent::BreakIncomeBegin { money, .. } => {
                    self.pre_break_money = Some(money);
                }
                PublicEvent::BreakIncomeEnd { money, .. } => {
                    if let Some(pre) = self.pre_break_money.take() {
                        self.breaks_log
                            .push([(money[0] - pre[0]) as f32, (money[1] - pre[1]) as f32]);
                    }
                }
                _ => {}
            }
        }
    }

    fn make_snapshot(&self, root_actor: u8) -> LeafSnapshot {
        let is_terminal = self.state.over;
        let leaf_actor = if is_terminal {
            root_actor
        } else {
            engine::to_move(&self.state)
        };
        let leaf_sign = if leaf_actor == root_actor { 1i8 } else { -1i8 };
        let vp_0 = self.state.scores.unwrap_or_else(|| {
            [
                self.state.players[0].victory_points(),
                self.state.players[1].victory_points(),
            ]
        });
        LeafSnapshot {
            state: self.state.clone(),
            is_terminal,
            leaf_actor,
            leaf_sign,
            break_log_idx: self.breaks_log.len(),
            appeal_0: [self.state.players[0].appeal, self.state.players[1].appeal],
            cons_0: [
                self.state.players[0].conservation,
                self.state.players[1].conservation,
            ],
            vp_0,
            turns_0: self.state.players[0].turns_taken + self.state.players[1].turns_taken,
        }
    }

    fn maybe_capture_snapshots(
        &mut self,
        root_actor: u8,
        target_mid: Option<i32>,
        target_leaf: i32,
        max_steps_p1: u32,
    ) {
        let at_turn = matches!(self.state.stack.last(), Some(Frame::Turn { .. }));
        let t_now = total_turns(&self.state);
        if let Some(t_mid) = target_mid {
            if self.snap_mid.is_none()
                && (self.state.over
                    || (at_turn && t_now >= t_mid)
                    || self.steps >= max_steps_p1)
            {
                self.snap_mid = Some(self.make_snapshot(root_actor));
            }
        }
        if self.snap_leaf.is_none()
            && (self.state.over
                || (at_turn && t_now >= target_leaf)
                || self.steps >= max_steps_p1)
        {
            self.snap_leaf = Some(self.make_snapshot(root_actor));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_action(
        &mut self,
        action_idx: usize,
        root_actor: u8,
        target_mid: Option<i32>,
        target_leaf: i32,
        max_steps_p1: u32,
        max_total_steps: u32,
        data: &GameData,
    ) {
        debug_assert!(!self.done);
        let chosen = self.opts[action_idx].clone();
        let (next_opts, evs) = public_events::capture_public_events_ret(|| {
            engine::step_trusted(&mut self.state, &chosen, data);
            advance_forced(&mut self.state, data)
        });
        self.observe_events(&evs);
        self.steps += 1;
        self.opts = next_opts;
        self.maybe_capture_snapshots(root_actor, target_mid, target_leaf, max_steps_p1);

        if self.state.over {
            self.done = true;
            self.truncated = false;
        } else if self.opts.is_empty() || self.steps >= max_total_steps {
            self.done = true;
            self.truncated = true;
        }
    }
}

struct WorldPairJob {
    game_id: i32,
    deal_seed: u64,
    decision_id: i32,
    world_idx: u8,
    root_actor: u8,
    root_turn: u16,
    frame_id: u8,
    map_ids: [u8; 2],
    horizon_leaf: u8,
    target_mid: Option<i32>,
    target_leaf: i32,
    sides: [TrajSide; 2],
    finalized: bool,
}

struct CompletedPairRecord {
    game_id: i32,
    deal_seed: u64,
    decision_id: i32,
    world_idx: u8,
    snap_horizon: u8,
    root_turn: u16,
    frame_id: u8,
    map_ids: [u8; 2],
    states: [GameState; 2],
    leaf_sign: [i8; 2],
    is_terminal: [bool; 2],
    z_win: [i8; 2],
    z_mgn: [i16; 2],
    z_leaf: [f32; 2],
    aux_targets: [[f32; 12]; 2],
}

/// Encoded batch of completed dual-horizon paired-CRN snapshots ready for `.npz` serialization.
pub struct EncodedPostLeafBatch {
    pub num_pairs: usize,
    pub pack_len: usize,
    pub v18_housing: bool,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub priv_sets: Vec<i16>,
    pub priv_positions: Vec<f32>,
    pub priv_scalars: Vec<f32>,
    pub game_id: Vec<i32>,
    pub deal_seed: Vec<u64>,
    pub decision_id: Vec<i32>,
    pub world_idx: Vec<u8>,
    pub snap_horizon: Vec<u8>,
    pub root_turn: Vec<u16>,
    pub frame_id: Vec<u8>,
    pub map_ids: Vec<u8>,
    pub leaf_sign: Vec<i8>,
    pub is_terminal: Vec<u8>,
    pub z_win: Vec<i8>,
    pub z_mgn: Vec<i16>,
    pub z_leaf: Vec<f32>,
    pub aux_targets: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn spawn_side_from_world(
    mut st: GameState,
    root_opt: &ActionKey,
    sub_opt: Option<&ActionKey>,
    root_actor: u8,
    target_mid: Option<i32>,
    target_leaf: i32,
    max_steps_p1: u32,
    data: &GameData,
) -> Option<TrajSide> {
    let mut side = TrajSide {
        state: st.clone(),
        opts: Vec::new(),
        steps: 0,
        done: false,
        truncated: false,
        pre_break_money: None,
        breaks_log: Vec::new(),
        snap_mid: None,
        snap_leaf: None,
    };
    let (opts1, evs1) = public_events::capture_public_events_ret(|| {
        engine::step_trusted(&mut st, root_opt, data);
        advance_forced(&mut st, data)
    });
    side.state = st;
    side.observe_events(&evs1);
    side.steps += 1;

    if let Some(sub) = sub_opt {
        if !side.state.over {
            let sub_legal = opts1.contains(sub);
            debug_assert!(
                sub_legal,
                "MacroCand.sub_opt must remain legal on fresh determinized world per macro_search.rs:704-709"
            );
            if !sub_legal {
                return None;
            }
            let (opts2, evs2) = public_events::capture_public_events_ret(|| {
                engine::step_trusted(&mut side.state, sub, data);
                advance_forced(&mut side.state, data)
            });
            side.observe_events(&evs2);
            side.steps += 1;
            side.opts = opts2;
        } else {
            side.opts = opts1;
        }
    } else {
        side.opts = opts1;
    }

    side.maybe_capture_snapshots(root_actor, target_mid, target_leaf, max_steps_p1);
    if side.state.over {
        side.done = true;
        side.truncated = false;
    } else if side.opts.is_empty() {
        side.done = true;
        side.truncated = true;
    }
    Some(side)
}

fn compute_side_targets(
    snap: &LeafSnapshot,
    side: &TrajSide,
    term_mgn_w: f32,
) -> (i8, i16, f32, [f32; 12]) {
    let final_st = &side.state;
    debug_assert!(final_st.over);
    let me = snap.leaf_actor as usize;
    let op = 1 - me;
    let wins = engine::winners(final_st);
    let z_win: i8 = if wins.contains(&snap.leaf_actor) {
        if wins.len() == 1 {
            1
        } else {
            0
        }
    } else {
        -1
    };
    let final_vp = final_st.scores.unwrap_or_else(|| {
        [
            final_st.players[0].victory_points(),
            final_st.players[1].victory_points(),
        ]
    });
    let z_mgn = (final_vp[me] - final_vp[op]) as i16;
    let w = term_mgn_w.clamp(0.0, 1.0);
    let z_leaf = (1.0 - w) * (z_win as f32) + w * ((z_mgn as f32) / 20.0).tanh();

    if snap.is_terminal {
        return (z_win, z_mgn, z_leaf, [0.0f32; 12]);
    }

    let post_breaks = &side.breaks_log[snap.break_log_idx..];
    let next_inc = post_breaks.first().copied().unwrap_or([0.0f32; 2]);
    let mut tot_inc = [0.0f32; 2];
    for &b in post_breaks {
        tot_inc[0] += b[0];
        tot_inc[1] += b[1];
    }
    let rem_breaks = post_breaks.len() as f32;
    let final_turns = final_st.players[0].turns_taken + final_st.players[1].turns_taken;
    let rem_turns = final_turns.saturating_sub(snap.turns_0) as f32;

    let raw = [
        next_inc[me],
        next_inc[op],
        tot_inc[me],
        tot_inc[op],
        rem_breaks,
        rem_turns,
        (final_st.players[me].appeal - snap.appeal_0[me]) as f32,
        (final_st.players[op].appeal - snap.appeal_0[op]) as f32,
        (final_st.players[me].conservation - snap.cons_0[me]) as f32,
        (final_st.players[op].conservation - snap.cons_0[op]) as f32,
        (final_vp[me] - snap.vp_0[me]) as f32,
        (final_vp[op] - snap.vp_0[op]) as f32,
    ];
    let mut aux = [0.0f32; 12];
    for ((out, &r), &div) in aux.iter_mut().zip(raw.iter()).zip(AUX12_DIVISORS.iter()) {
        *out = r / div;
    }
    (z_win, z_mgn, z_leaf, aux)
}

/// Pure `PolicyOnly` batched continuation runner turning captured close decisions into
/// unbiased dual-horizon (`t+8` & `t+H`) paired-CRN training records.
pub struct PostLeafContinuationRunner {
    cfg: PostLeafContinuationConfig,
    pool: rayon::ThreadPool,
    jobs: Vec<WorldPairJob>,
    pending_targets: Vec<(usize, usize)>,
    completed: Vec<CompletedPairRecord>,
    stats: PostLeafStats,
}

impl PostLeafContinuationRunner {
    pub fn new(
        captured: Vec<CapturedClosePair>,
        cfg: PostLeafContinuationConfig,
        data: &GameData,
    ) -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.num_threads.max(1))
            .build()
            .expect("failed to build PostLeafContinuationRunner rayon pool");
        let k_pair = cfg.k_pair.max(1);
        let decisions_input = captured.len();

        let spawned: Vec<(Option<WorldPairJob>, bool)> = pool.install(|| {
            captured
                .par_iter()
                .flat_map_iter(|d| {
                    let h_leaf = d.horizon_turns.max(1);
                    let root_t_i32 = total_turns(&d.root_state);
                    let target_mid = if cfg.mid_horizon_turns > 0 && h_leaf > cfg.mid_horizon_turns
                    {
                        Some(root_t_i32 + cfg.mid_horizon_turns)
                    } else {
                        None
                    };
                    let target_leaf = root_t_i32 + h_leaf;
                    (0..k_pair).map(move |k| {
                        let w_seed = mix64(
                            d.det_seed_base
                                ^ (((k as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                        );
                        let mut det_rng = GameRng::fast(w_seed);
                        let base_world = determinize::constrained_determinize_v2_with_belief(
                            &d.root_state,
                            d.root_actor,
                            &d.knowledge,
                            &mut det_rng,
                            data,
                            cfg.belief_final_beta,
                        );
                        let side_a = spawn_side_from_world(
                            base_world.clone(),
                            &d.cand_a_root,
                            d.cand_a_sub.as_ref(),
                            d.root_actor,
                            target_mid,
                            target_leaf,
                            cfg.max_steps_p1,
                            data,
                        );
                        let side_b = spawn_side_from_world(
                            base_world,
                            &d.cand_b_root,
                            d.cand_b_sub.as_ref(),
                            d.root_actor,
                            target_mid,
                            target_leaf,
                            cfg.max_steps_p1,
                            data,
                        );
                        match (side_a, side_b) {
                            (Some(sa), Some(sb)) => (
                                Some(WorldPairJob {
                                    game_id: d.game_id,
                                    deal_seed: d.deal_seed,
                                    decision_id: d.decision_id,
                                    world_idx: k as u8,
                                    root_actor: d.root_actor,
                                    root_turn: d.root_turn,
                                    frame_id: frame_kind_to_u8(d.frame_kind),
                                    map_ids: [d.map_ids[0] as u8, d.map_ids[1] as u8],
                                    horizon_leaf: h_leaf.min(255) as u8,
                                    target_mid,
                                    target_leaf,
                                    sides: [sa, sb],
                                    finalized: false,
                                }),
                                false,
                            ),
                            _ => (None, true),
                        }
                    })
                })
                .collect()
        });

        let mut jobs = Vec::with_capacity(spawned.len());
        let mut sub_opt_mismatch = 0usize;
        for (j_opt, mis) in spawned {
            if mis {
                sub_opt_mismatch += 1;
            }
            if let Some(j) = j_opt {
                jobs.push(j);
            }
        }
        let worlds_spawned = jobs.len();
        let mut runner = Self {
            cfg,
            pool,
            jobs,
            pending_targets: Vec::new(),
            completed: Vec::new(),
            stats: PostLeafStats {
                decisions_input,
                worlds_spawned,
                sub_opt_mismatch,
                ..Default::default()
            },
        };
        runner.harvest_finished_jobs();
        runner
    }

    pub fn is_done(&self) -> bool {
        self.pending_targets.is_empty() && self.jobs.iter().all(|j| j.finalized)
    }

    pub fn stats(&self) -> PostLeafStats {
        self.stats
    }

    pub fn completed_pair_count(&self) -> usize {
        self.completed.len()
    }

    fn harvest_finished_jobs(&mut self) {
        let mid_h = self.cfg.mid_horizon_turns.clamp(1, 255) as u8;
        let mgn_w = self.cfg.term_mgn_w;
        for j in &mut self.jobs {
            if j.finalized {
                continue;
            }
            if !(j.sides[0].done && j.sides[1].done) {
                continue;
            }
            j.finalized = true;
            if j.sides[0].truncated
                || j.sides[1].truncated
                || !j.sides[0].state.over
                || !j.sides[1].state.over
            {
                self.stats.truncated_worlds += 1;
                continue;
            }
            let snap_specs: [(u8, Option<LeafSnapshot>, Option<LeafSnapshot>, bool); 2] = [
                (
                    mid_h,
                    j.sides[0].snap_mid.take(),
                    j.sides[1].snap_mid.take(),
                    true,
                ),
                (
                    j.horizon_leaf,
                    j.sides[0].snap_leaf.take(),
                    j.sides[1].snap_leaf.take(),
                    false,
                ),
            ];
            for (h_tag, sa_opt, sb_opt, is_mid) in snap_specs {
                let (Some(sa), Some(sb)) = (sa_opt, sb_opt) else {
                    continue;
                };
                if sa.is_terminal && sb.is_terminal {
                    self.stats.dropped_both_terminal += 1;
                    continue;
                }
                let (zwa, zma, zla, aux_a) = compute_side_targets(&sa, &j.sides[0], mgn_w);
                let (zwb, zmb, zlb, aux_b) = compute_side_targets(&sb, &j.sides[1], mgn_w);
                self.completed.push(CompletedPairRecord {
                    game_id: j.game_id,
                    deal_seed: j.deal_seed,
                    decision_id: j.decision_id,
                    world_idx: j.world_idx,
                    snap_horizon: h_tag,
                    root_turn: j.root_turn,
                    frame_id: j.frame_id,
                    map_ids: j.map_ids,
                    states: [sa.state, sb.state],
                    leaf_sign: [sa.leaf_sign, sb.leaf_sign],
                    is_terminal: [sa.is_terminal, sb.is_terminal],
                    z_win: [zwa, zwb],
                    z_mgn: [zma, zmb],
                    z_leaf: [zla, zlb],
                    aux_targets: [aux_a, aux_b],
                });
                self.stats.kept_pairs += 1;
                if is_mid {
                    self.stats.kept_pairs_mid += 1;
                } else {
                    self.stats.kept_pairs_leaf += 1;
                }
            }
        }
    }

    /// Encode the next packed `PolicyOnly` batch (`privileged = false`) into caller-owned pinned
    /// staging buffers. Strictly idempotent on `BufferTooSmall`.
    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: &mut PackedOptionBuffers<'_>,
        data: &GameData,
    ) -> Result<Option<(usize, usize, usize)>, PpoError> {
        if !self.pending_targets.is_empty() {
            return Err(PpoError::InvalidState(
                "submit_actions must be called before next_batch_into".to_string(),
            ));
        }
        let cap = self.cfg.max_batch_size.max(64);
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
        };
        let (enc_res, targets) = {
            let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(cap);
            let mut targets: Vec<(usize, usize)> = Vec::with_capacity(cap);
            'outer: for (ji, job) in self.jobs.iter().enumerate() {
                if job.finalized {
                    continue;
                }
                for (si, side) in job.sides.iter().enumerate() {
                    if !side.done {
                        items.push((&side.state, side.opts.as_slice()));
                        targets.push((ji, si));
                        if items.len() >= cap {
                            break 'outer;
                        }
                    }
                }
            }
            if items.is_empty() {
                return Ok(None);
            }
            let enc_res = self
                .pool
                .install(|| {
                    encode_batch_packed_into(&items, enc_cfg, data, state_bufs, Some(opt_bufs))
                })
                .map_err(PpoError::BufferTooSmall)?;
            (enc_res, targets)
        };
        self.pending_targets = targets;
        Ok(Some((
            enc_res.batch_size,
            enc_res.total_options,
            enc_res.pack_len,
        )))
    }

    /// Submit greedy `i32` action indices (`argmax` over policy logits) for the pending batch.
    pub fn submit_actions(&mut self, actions: &[i32], data: &GameData) -> Result<(), PpoError> {
        if self.pending_targets.is_empty() {
            return Err(PpoError::InvalidState(
                "submit_actions called with no pending batch".to_string(),
            ));
        }
        if actions.len() != self.pending_targets.len() {
            return Err(PpoError::InvalidAction(format!(
                "actions len {} != pending batch {}",
                actions.len(),
                self.pending_targets.len()
            )));
        }
        // Validate every action BEFORE mutating!
        for (&(ji, si), &a) in self.pending_targets.iter().zip(actions.iter()) {
            let n_opts = self.jobs[ji].sides[si].opts.len();
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "job {ji} side {si}: action {a} out of range [0, {n_opts})"
                )));
            }
        }
        let targets = std::mem::take(&mut self.pending_targets);
        self.stats.total_policy_steps += targets.len() as u64;

        // Group up to 2 side actions per job so Rayon mutates disjoint jobs cleanly!
        let mut job_acts: Vec<[Option<usize>; 2]> = vec![[None, None]; self.jobs.len()];
        for (&(ji, si), &a) in targets.iter().zip(actions.iter()) {
            job_acts[ji][si] = Some(a as usize);
        }
        let max_p1 = self.cfg.max_steps_p1;
        let max_tot = self.cfg.max_steps_p1.saturating_add(self.cfg.max_steps_p2);
        self.pool.install(|| {
            self.jobs.par_iter_mut().enumerate().for_each(|(ji, job)| {
                let acts = job_acts[ji];
                if acts[0].is_none() && acts[1].is_none() {
                    return;
                }
                let ra = job.root_actor;
                let tm = job.target_mid;
                let tl = job.target_leaf;
                for (side, act_opt) in job.sides.iter_mut().zip(acts.iter()) {
                    if let Some(a) = *act_opt {
                        side.step_action(a, ra, tm, tl, max_p1, max_tot, data);
                    }
                }
            });
        });
        self.harvest_finished_jobs();
        Ok(())
    }

    /// Encode and drain all completed dual-horizon paired-CRN snapshots into tight packed `v18`
    /// (`privileged = true`) tensors ready for `.npz` writing!
    pub fn drain_encoded_pairs(&mut self, data: &GameData) -> EncodedPostLeafBatch {
        let recs = std::mem::take(&mut self.completed);
        let p = recs.len();
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
        };
        if p == 0 {
            return EncodedPostLeafBatch {
                num_pairs: 0,
                pack_len: 1,
                v18_housing: self.cfg.v18_housing,
                scalars: Vec::new(),
                context: Vec::new(),
                packed_card_ids: Vec::new(),
                packed_set_extras: Vec::new(),
                packed_slot_kind: Vec::new(),
                maps_dyn: Vec::new(),
                maps_bid: Vec::new(),
                priv_sets: Vec::new(),
                priv_positions: Vec::new(),
                priv_scalars: Vec::new(),
                game_id: Vec::new(),
                deal_seed: Vec::new(),
                decision_id: Vec::new(),
                world_idx: Vec::new(),
                snap_horizon: Vec::new(),
                root_turn: Vec::new(),
                frame_id: Vec::new(),
                map_ids: Vec::new(),
                leaf_sign: Vec::new(),
                is_terminal: Vec::new(),
                z_win: Vec::new(),
                z_mgn: Vec::new(),
                z_leaf: Vec::new(),
                aux_targets: Vec::new(),
            };
        }

        let b = p * 2;
        let n_sc = cfg.total_scalars();
        let n_slots = cfg.n_set_slots();
        let se = cfg.set_extra_stride();
        let cf = cfg.cell_feature_stride();
        let map_stride = 2 * EV::N_CELLS * cf;
        // Exact `v17.rs:123` `PACKED_SLOT_KIND_PAD = 8` sentinel (n_set_slices for 2p)
        const PACKED_SLOT_KIND_PAD_2P: u8 = 8;

        // Only encode non-terminal rows (`!is_terminal && !over && !stack.is_empty()`) so
        // `v17::encode_batch_packed_into` NEVER sees an empty-stack terminal state!
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(b);
        let mut non_term_dst_rows: Vec<usize> = Vec::with_capacity(b);
        for (pi, r) in recs.iter().enumerate() {
            for s in 0..2 {
                if !r.is_terminal[s] && !r.states[s].over && !r.states[s].stack.is_empty() {
                    items.push((&r.states[s], &empty_opts[..]));
                    non_term_dst_rows.push(pi * 2 + s);
                }
            }
        }
        let b_nt = items.len();

        let (
            pk,
            scalars,
            context,
            packed_card_ids,
            packed_set_extras,
            packed_slot_kind,
            maps_dyn,
            maps_bid,
            priv_sets,
            priv_positions,
            priv_scalars,
        ) = if b_nt == 0 {
            let pk = 1usize;
            (
                pk,
                vec![0.0f32; b * n_sc],
                vec![0i16; b * 2],
                vec![0i16; b * pk],
                vec![0.0f32; b * pk * se],
                vec![PACKED_SLOT_KIND_PAD_2P; b * pk],
                vec![0u8; b * map_stride],
                vec![0i16; b * 2],
                vec![0i16; b * EV::PRIV_SLOTS],
                vec![0.0f32; b * EV::PRIV_SLOTS],
                vec![0.0f32; b * EV::PRIV_SCALARS],
            )
        } else if b_nt == b {
            let mut scalars = vec![0.0f32; b * n_sc];
            let mut context = vec![0i16; b * 2];
            let mut packed_card_ids = vec![0i16; b * n_slots];
            let mut packed_set_extras = vec![0.0f32; b * n_slots * se];
            let mut packed_slot_kind = vec![PACKED_SLOT_KIND_PAD_2P; b * n_slots];
            let mut maps_dyn = vec![0u8; b * map_stride];
            let mut maps_bid = vec![0i16; b * 2];
            let mut priv_sets = vec![0i16; b * EV::PRIV_SLOTS];
            let mut priv_positions = vec![0.0f32; b * EV::PRIV_SLOTS];
            let mut priv_scalars = vec![0.0f32; b * EV::PRIV_SCALARS];
            let enc_res = {
                let mut sb = PackedStateBuffers {
                    scalars: &mut scalars,
                    context: &mut context,
                    packed_card_ids: &mut packed_card_ids,
                    packed_set_extras: &mut packed_set_extras,
                    packed_slot_kind: &mut packed_slot_kind,
                    maps_dyn: &mut maps_dyn,
                    maps_bid: &mut maps_bid,
                    priv_sets: Some(&mut priv_sets),
                    priv_positions: Some(&mut priv_positions),
                    priv_scalars: Some(&mut priv_scalars),
                };
                self.pool
                    .install(|| encode_batch_packed_into(&items, cfg, data, &mut sb, None))
                    .expect("exact-sized state buffer cannot overflow")
            };
            let pk = enc_res.pack_len.max(1);
            packed_card_ids.truncate(b * pk);
            packed_set_extras.truncate(b * pk * se);
            packed_slot_kind.truncate(b * pk);
            (
                pk,
                scalars,
                context,
                packed_card_ids,
                packed_set_extras,
                packed_slot_kind,
                maps_dyn,
                maps_bid,
                priv_sets,
                priv_positions,
                priv_scalars,
            )
        } else {
            // Mixed-terminal batch: encode compact `b_nt` non-terminal states, then scatter into
            // `[P, 2, ...]` leaving terminal rows cleanly padded (`packed_slot_kind = 8`, zeros).
            let mut t_scalars = vec![0.0f32; b_nt * n_sc];
            let mut t_context = vec![0i16; b_nt * 2];
            let mut t_packed_card_ids = vec![0i16; b_nt * n_slots];
            let mut t_packed_set_extras = vec![0.0f32; b_nt * n_slots * se];
            let mut t_packed_slot_kind = vec![PACKED_SLOT_KIND_PAD_2P; b_nt * n_slots];
            let mut t_maps_dyn = vec![0u8; b_nt * map_stride];
            let mut t_maps_bid = vec![0i16; b_nt * 2];
            let mut t_priv_sets = vec![0i16; b_nt * EV::PRIV_SLOTS];
            let mut t_priv_positions = vec![0.0f32; b_nt * EV::PRIV_SLOTS];
            let mut t_priv_scalars = vec![0.0f32; b_nt * EV::PRIV_SCALARS];
            let enc_res = {
                let mut sb = PackedStateBuffers {
                    scalars: &mut t_scalars,
                    context: &mut t_context,
                    packed_card_ids: &mut t_packed_card_ids,
                    packed_set_extras: &mut t_packed_set_extras,
                    packed_slot_kind: &mut t_packed_slot_kind,
                    maps_dyn: &mut t_maps_dyn,
                    maps_bid: &mut t_maps_bid,
                    priv_sets: Some(&mut t_priv_sets),
                    priv_positions: Some(&mut t_priv_positions),
                    priv_scalars: Some(&mut t_priv_scalars),
                };
                self.pool
                    .install(|| encode_batch_packed_into(&items, cfg, data, &mut sb, None))
                    .expect("exact-sized non-terminal state buffer cannot overflow")
            };
            let pk = enc_res.pack_len.max(1);
            let mut scalars = vec![0.0f32; b * n_sc];
            let mut context = vec![0i16; b * 2];
            let mut packed_card_ids = vec![0i16; b * pk];
            let mut packed_set_extras = vec![0.0f32; b * pk * se];
            let mut packed_slot_kind = vec![PACKED_SLOT_KIND_PAD_2P; b * pk];
            let mut maps_dyn = vec![0u8; b * map_stride];
            let mut maps_bid = vec![0i16; b * 2];
            let mut priv_sets = vec![0i16; b * EV::PRIV_SLOTS];
            let mut priv_positions = vec![0.0f32; b * EV::PRIV_SLOTS];
            let mut priv_scalars = vec![0.0f32; b * EV::PRIV_SCALARS];

            let pk_se = pk * se;
            for (src_row, &dst_row) in non_term_dst_rows.iter().enumerate() {
                scalars[dst_row * n_sc..(dst_row + 1) * n_sc]
                    .copy_from_slice(&t_scalars[src_row * n_sc..(src_row + 1) * n_sc]);
                context[dst_row * 2..(dst_row + 1) * 2]
                    .copy_from_slice(&t_context[src_row * 2..(src_row + 1) * 2]);
                packed_card_ids[dst_row * pk..(dst_row + 1) * pk]
                    .copy_from_slice(&t_packed_card_ids[src_row * pk..(src_row + 1) * pk]);
                packed_set_extras[dst_row * pk_se..(dst_row + 1) * pk_se]
                    .copy_from_slice(&t_packed_set_extras[src_row * pk_se..(src_row + 1) * pk_se]);
                packed_slot_kind[dst_row * pk..(dst_row + 1) * pk]
                    .copy_from_slice(&t_packed_slot_kind[src_row * pk..(src_row + 1) * pk]);
                maps_dyn[dst_row * map_stride..(dst_row + 1) * map_stride]
                    .copy_from_slice(&t_maps_dyn[src_row * map_stride..(src_row + 1) * map_stride]);
                maps_bid[dst_row * 2..(dst_row + 1) * 2]
                    .copy_from_slice(&t_maps_bid[src_row * 2..(src_row + 1) * 2]);
                priv_sets[dst_row * EV::PRIV_SLOTS..(dst_row + 1) * EV::PRIV_SLOTS]
                    .copy_from_slice(&t_priv_sets[src_row * EV::PRIV_SLOTS..(src_row + 1) * EV::PRIV_SLOTS]);
                priv_positions[dst_row * EV::PRIV_SLOTS..(dst_row + 1) * EV::PRIV_SLOTS]
                    .copy_from_slice(
                        &t_priv_positions[src_row * EV::PRIV_SLOTS..(src_row + 1) * EV::PRIV_SLOTS],
                    );
                priv_scalars[dst_row * EV::PRIV_SCALARS..(dst_row + 1) * EV::PRIV_SCALARS]
                    .copy_from_slice(
                        &t_priv_scalars[src_row * EV::PRIV_SCALARS..(src_row + 1) * EV::PRIV_SCALARS],
                    );
            }
            (
                pk,
                scalars,
                context,
                packed_card_ids,
                packed_set_extras,
                packed_slot_kind,
                maps_dyn,
                maps_bid,
                priv_sets,
                priv_positions,
                priv_scalars,
            )
        };

        let mut game_id = Vec::with_capacity(p);
        let mut deal_seed = Vec::with_capacity(p);
        let mut decision_id = Vec::with_capacity(p);
        let mut world_idx = Vec::with_capacity(p);
        let mut snap_horizon = Vec::with_capacity(p);
        let mut root_turn = Vec::with_capacity(p);
        let mut frame_id = Vec::with_capacity(p);
        let mut map_ids = Vec::with_capacity(p * 2);
        let mut leaf_sign = Vec::with_capacity(b);
        let mut is_terminal = Vec::with_capacity(b);
        let mut z_win = Vec::with_capacity(b);
        let mut z_mgn = Vec::with_capacity(b);
        let mut z_leaf = Vec::with_capacity(b);
        let mut aux_targets = Vec::with_capacity(b * 12);

        for r in recs {
            game_id.push(r.game_id);
            deal_seed.push(r.deal_seed);
            decision_id.push(r.decision_id);
            world_idx.push(r.world_idx);
            snap_horizon.push(r.snap_horizon);
            root_turn.push(r.root_turn);
            frame_id.push(r.frame_id);
            map_ids.extend_from_slice(&r.map_ids);
            leaf_sign.extend_from_slice(&r.leaf_sign);
            let t0 = r.is_terminal[0] || r.states[0].over || r.states[0].stack.is_empty();
            let t1 = r.is_terminal[1] || r.states[1].over || r.states[1].stack.is_empty();
            is_terminal.push(u8::from(t0));
            is_terminal.push(u8::from(t1));
            z_win.extend_from_slice(&r.z_win);
            z_mgn.extend_from_slice(&r.z_mgn);
            z_leaf.extend_from_slice(&r.z_leaf);
            aux_targets.extend_from_slice(&r.aux_targets[0]);
            aux_targets.extend_from_slice(&r.aux_targets[1]);
        }

        EncodedPostLeafBatch {
            num_pairs: p,
            pack_len: pk,
            v18_housing: self.cfg.v18_housing,
            scalars,
            context,
            packed_card_ids,
            packed_set_extras,
            packed_slot_kind,
            maps_dyn,
            maps_bid,
            priv_sets,
            priv_positions,
            priv_scalars,
            game_id,
            deal_seed,
            decision_id,
            world_idx,
            snap_horizon,
            root_turn,
            frame_id,
            map_ids,
            leaf_sign,
            is_terminal,
            z_win,
            z_mgn,
            z_leaf,
            aux_targets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::public_events::PublicKnowledgeTracker;

    #[test]
    fn post_leaf_continuation_dual_horizon_and_aux12_invariants() {
        let gd = game_data();
        let mut st = engine::new_game_with_seat_maps(20310042, [MapId::Map0, MapId::Map0], gd, false);
        let mut pk = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];
        let mut rng: u64 = 0xCAFE_1234_5678_9ABC;

        // Play to midgame Turn 10 while feeding trackers
        let mut steps = 0usize;
        while !st.over && total_turns(&st) < 10 && steps < 400 {
            let (opts, evs) =
                public_events::capture_public_events_ret(|| advance_forced(&mut st, gd));
            pk[0].observe_all(&evs);
            pk[1].observe_all(&evs);
            if st.over || opts.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let chosen = opts[(rng as usize) % opts.len()].clone();
            let evs2 = public_events::capture_public_events(|| {
                engine::step_trusted(&mut st, &chosen, gd);
            });
            pk[0].observe_all(&evs2);
            pk[1].observe_all(&evs2);
            steps += 1;
        }
        let (opts, evs) = public_events::capture_public_events_ret(|| advance_forced(&mut st, gd));
        pk[0].observe_all(&evs);
        pk[1].observe_all(&evs);
        assert!(!st.over && opts.len() >= 2);
        let actor = engine::to_move(&st);
        let cap = CapturedClosePair {
            game_id: 0,
            deal_seed: 20310042,
            decision_id: 1,
            root_state: st.clone(),
            knowledge: pk[actor as usize].clone(),
            root_actor: actor,
            root_turn: (st.players[0].turns_taken + st.players[1].turns_taken),
            frame_kind: st.stack.last().map(Frame::kind_str).unwrap_or("turn"),
            map_ids: st.seat_maps,
            cand_a_root: opts[0].clone(),
            cand_a_sub: None,
            cand_b_root: opts[1].clone(),
            cand_b_sub: None,
            det_seed_base: 0x1337_BEEF_CAFE_0001,
            horizon_turns: 16,
            search_delta_q: 0.04,
            search_t_stat: 0.8,
        };

        let cfg = PostLeafContinuationConfig {
            k_pair: 2,
            mid_horizon_turns: 8,
            max_steps_p1: 300,
            max_steps_p2: 1200,
            max_batch_size: 64,
            num_threads: 2,
            v18_housing: true,
            term_mgn_w: 0.15,
            belief_final_beta: 0.0,
        };
        let mut runner = PostLeafContinuationRunner::new(vec![cap], cfg, gd);
        let max_b = 64usize;
        let max_m = max_b * 128;
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let mut scalars = vec![0.0f32; max_b * enc_cfg.total_scalars()];
        let mut context = vec![0i16; max_b * 2];
        let mut packed_card_ids = vec![0i16; max_b * enc_cfg.n_set_slots()];
        let mut packed_set_extras =
            vec![0.0f32; max_b * enc_cfg.n_set_slots() * enc_cfg.set_extra_stride()];
        let mut packed_slot_kind = vec![0u8; max_b * enc_cfg.n_set_slots()];
        let mut maps_dyn = vec![0u8; max_b * 2 * EV::N_CELLS * enc_cfg.cell_feature_stride()];
        let mut maps_bid = vec![0i16; max_b * 2];
        let mut option_words = vec![0i16; max_m * 3];
        let mut option_cards = vec![0i16; max_m * 5];
        let mut option_numbers = vec![0.0f32; max_m * EV::OPTION_NUMBERS];
        let mut option_cell_ids = vec![0u8; max_m * EV::MAX_OPTION_CELLS];
        let mut option_packed_slots = vec![0i16; max_m * 5];
        let mut option_build_cat = vec![0u8; max_m];
        let mut counts = vec![0i32; max_b];
        let mut owner = vec![0i32; max_m];

        while !runner.is_done() {
            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut packed_card_ids,
                packed_set_extras: &mut packed_set_extras,
                packed_slot_kind: &mut packed_slot_kind,
                maps_dyn: &mut maps_dyn,
                maps_bid: &mut maps_bid,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            let mut ob = PackedOptionBuffers {
                option_words: &mut option_words,
                option_cards: &mut option_cards,
                option_numbers: &mut option_numbers,
                option_cell_ids: &mut option_cell_ids,
                option_packed_slots: &mut option_packed_slots,
                option_build_cat: &mut option_build_cat,
                counts: &mut counts,
                owner: &mut owner,
            };
            let Some((bs, _m, _pk)) = runner.next_batch_into(&mut sb, &mut ob, gd).unwrap() else {
                break;
            };
            let mut acts = Vec::with_capacity(bs);
            for &c in counts.iter().take(bs) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                acts.push((rng as usize % (c as usize)) as i32);
            }
            runner.submit_actions(&acts, gd).unwrap();
        }
        let st_out = runner.stats();
        assert_eq!(st_out.sub_opt_mismatch, 0);
        assert_eq!(st_out.truncated_worlds, 0);
        assert!(st_out.kept_pairs >= 2, "expected dual-horizon kept pairs, got {st_out:?}");

        let batch = runner.drain_encoded_pairs(gd);
        assert_eq!(batch.num_pairs, st_out.kept_pairs);
        assert!(batch.snap_horizon.contains(&8), "missing t+8 TD anchor snapshots");
        for i in 0..batch.num_pairs {
            assert!(batch.is_terminal[i * 2] == 0 || batch.is_terminal[i * 2 + 1] == 0);
            for s in 0..2 {
                let idx = i * 2 + s;
                assert!(batch.leaf_sign[idx] == 1 || batch.leaf_sign[idx] == -1);
                let aux = &batch.aux_targets[idx * 12..(idx + 1) * 12];
                assert!(aux.iter().all(|v| v.is_finite()));
                // Post-final-break invariant: if rem_breaks == 0.0, all break income targets MUST be exact 0.0!
                if aux[4] == 0.0 {
                    assert_eq!(aux[0], 0.0);
                    assert_eq!(aux[1], 0.0);
                    assert_eq!(aux[2], 0.0);
                    assert_eq!(aux[3], 0.0);
                }
            }
        }
    }

    #[test]
    fn drain_encoded_pairs_handles_mixed_terminal_empty_stack() {
        let gd = game_data();
        let mut st_live =
            engine::new_game_with_seat_maps(20310099, [MapId::Map0, MapId::Plan1a], gd, false);
        while !st_live.over && !matches!(st_live.stack.last(), Some(Frame::Turn { .. })) {
            let opts = advance_forced(&mut st_live, gd);
            assert!(!opts.is_empty());
            engine::step_trusted(&mut st_live, &opts[0], gd);
        }
        assert!(!st_live.over && !st_live.stack.is_empty());

        // Synthetic terminal state with explicitly empty stack (exact `v17.rs:1827` trigger!)
        let mut st_term = st_live.clone();
        st_term.over = true;
        st_term.scores = Some([22, 10]);
        st_term.stack.clear();
        assert!(st_term.over && st_term.stack.is_empty());

        let cfg = PostLeafContinuationConfig {
            num_threads: 1,
            v18_housing: true,
            ..PostLeafContinuationConfig::default()
        };
        let mut runner = PostLeafContinuationRunner::new(Vec::new(), cfg, gd);
        runner.completed.push(CompletedPairRecord {
            game_id: 0,
            deal_seed: 20310099,
            decision_id: 7,
            world_idx: 0,
            snap_horizon: 16,
            root_turn: 24,
            frame_id: 1,
            map_ids: [0, 2],
            states: [st_term.clone(), st_live.clone()],
            leaf_sign: [1, 1],
            is_terminal: [true, false],
            z_win: [1, -1],
            z_mgn: [12, -4],
            z_leaf: [0.93, -0.88],
            aux_targets: [[0.0; 12], [0.2; 12]],
        });
        runner.completed.push(CompletedPairRecord {
            game_id: 0,
            deal_seed: 20310099,
            decision_id: 7,
            world_idx: 1,
            snap_horizon: 16,
            root_turn: 24,
            frame_id: 1,
            map_ids: [0, 2],
            states: [st_live, st_term],
            leaf_sign: [1, 1],
            is_terminal: [false, true],
            z_win: [-1, 1],
            z_mgn: [-4, 12],
            z_leaf: [-0.88, 0.93],
            aux_targets: [[0.2; 12], [0.0; 12]],
        });

        let batch = runner.drain_encoded_pairs(gd);
        assert_eq!(batch.num_pairs, 2);
        assert!(batch.pack_len >= 1);
        assert_eq!(batch.is_terminal, vec![1u8, 0u8, 0u8, 1u8]);

        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let n_sc = enc_cfg.total_scalars();
        let pk = batch.pack_len;
        let se = enc_cfg.set_extra_stride();
        let map_stride = 2 * EV::N_CELLS * enc_cfg.cell_feature_stride();

        // Terminal rows (0 and 3) MUST be zero-padded with `packed_slot_kind == 8`!
        for term_row in [0usize, 3usize] {
            assert!(batch.scalars[term_row * n_sc..(term_row + 1) * n_sc]
                .iter()
                .all(|&v| v == 0.0));
            assert!(batch.context[term_row * 2..(term_row + 1) * 2]
                .iter()
                .all(|&v| v == 0));
            assert!(batch.packed_card_ids[term_row * pk..(term_row + 1) * pk]
                .iter()
                .all(|&v| v == 0));
            assert!(batch.packed_set_extras[term_row * pk * se..(term_row + 1) * pk * se]
                .iter()
                .all(|&v| v == 0.0));
            assert!(batch.packed_slot_kind[term_row * pk..(term_row + 1) * pk]
                .iter()
                .all(|&v| v == 8));
            assert!(batch.maps_dyn[term_row * map_stride..(term_row + 1) * map_stride]
                .iter()
                .all(|&v| v == 0));
            assert!(batch.maps_bid[term_row * 2..(term_row + 1) * 2]
                .iter()
                .all(|&v| v == 0));
            assert!(batch.priv_sets[term_row * EV::PRIV_SLOTS..(term_row + 1) * EV::PRIV_SLOTS]
                .iter()
                .all(|&v| v == 0));
            assert!(batch.priv_positions
                [term_row * EV::PRIV_SLOTS..(term_row + 1) * EV::PRIV_SLOTS]
                .iter()
                .all(|&v| v == 0.0));
            assert!(batch.priv_scalars
                [term_row * EV::PRIV_SCALARS..(term_row + 1) * EV::PRIV_SCALARS]
                .iter()
                .all(|&v| v == 0.0));
        }

        // Non-terminal rows (1 and 2) encode the same `st_live` and MUST match bit-for-bit!
        assert_eq!(
            &batch.scalars[n_sc..2 * n_sc],
            &batch.scalars[2 * n_sc..3 * n_sc]
        );
        assert_eq!(
            &batch.packed_card_ids[pk..2 * pk],
            &batch.packed_card_ids[2 * pk..3 * pk]
        );
        assert_eq!(
            &batch.packed_slot_kind[pk..2 * pk],
            &batch.packed_slot_kind[2 * pk..3 * pk]
        );
        assert!(batch.packed_card_ids[pk..2 * pk].iter().any(|&c| c > 0));
    }
}
