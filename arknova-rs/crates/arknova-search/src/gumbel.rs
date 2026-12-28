//! Macro-Aware 13-Bucket Gumbel MCTS (Danihelka et al., ICLR 2022) with:
//! - `act_build` 13-bucket stratified root candidate guarantee (`buckets::stratified_build_candidates`)
//! - Tiered node budgets + Playout Cap Randomization
//! - In-tree high-confidence sub-decision passthrough compression
//! - Strict perspective sign backup (`cur_actor != parent_actor` => negate; same-player => preserve)
//! - Zero-leak 6-zone root determinization (`determinize::determinize`)
//! - Synchronized Multi-World Root-Parallel PIMC-Gumbel (`num_worlds = K >= 1`) with exact
//!   control-variate pooled Completed-Q across `K` independent determinized worlds (`K == 1` is
//!   bit-identical to single-world Gumbel MCTS)

use crate::buckets::stratified_build_candidates;
use crate::endgame::advance_forced;
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};

/// Auto-advance forced 1-option frames while updating an optional `PublicHistoryTracker`.
fn advance_forced_with_history(
    state: &mut GameState,
    mut history: Option<&mut PublicHistoryTracker>,
    data: &GameData,
) -> Vec<ActionKey> {
    if history.is_none() {
        return advance_forced(state, data);
    }
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.len() != 1 {
            return opts;
        }
        let actor = engine::to_move(state);
        if let Some(ref mut hist) = history {
            let snap = PublicPreSnap::capture(state, actor);
            engine::step_trusted(state, &opts[0], data);
            hist.record_public_action_snap(actor, &snap, &opts[0], state, data);
        } else {
            engine::step_trusted(state, &opts[0], data);
        }
    }
    Vec::new()
}

#[derive(Copy, Clone, Debug)]
pub struct GumbelConfig {
    pub full_sims_strategic: u32,
    pub fast_sims_strategic: u32,
    pub full_sims_build: u32,
    pub sub_sims: u32,
    pub fast_sims_sub: u32,
    pub full_search_prob: f32,
    pub sub_search_prob_mult: f32,
    pub passthrough_prob_thresh: f32,
    pub max_passthrough_steps: usize,
    pub max_considered_actions: usize,
    pub build_per_bucket_k: usize,
    pub build_max_cands: usize,
    pub c_visit: f32,
    pub c_scale: f32,
    pub q_rescale_floor: f32,
    pub full_gumbel_scale: f32,
    pub fast_gumbel_scale: f32,
    pub add_gumbel_noise: bool,
    pub use_privileged_value: bool,
    pub num_worlds: usize,
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            full_sims_strategic: 64,
            fast_sims_strategic: 12,
            full_sims_build: 24,
            sub_sims: 12,
            fast_sims_sub: 8,
            full_search_prob: 0.30,
            sub_search_prob_mult: 1.0,
            passthrough_prob_thresh: 0.90,
            max_passthrough_steps: 6,
            max_considered_actions: 8,
            build_per_bucket_k: 2,
            build_max_cands: 24,
            c_visit: 50.0,
            c_scale: 0.1,
            q_rescale_floor: 0.25,
            full_gumbel_scale: 1.0,
            fast_gumbel_scale: 0.25,
            add_gumbel_noise: true,
            use_privileged_value: false,
            num_worlds: 1,
        }
    }
}

#[inline]
pub fn is_strategic_frame(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::Turn { .. }
            | Frame::Upgrade { .. }
            | Frame::UpgradeOrWorker { .. }
            | Frame::SetupKeep { .. }
            | Frame::ActionDraft { .. }
    )
}

#[inline]
pub fn terminal_value_for_actor(state: &GameState, actor: u8) -> f32 {
    debug_assert!(state.over);
    let win = engine::winners(state);
    let outcome = if win.contains(&actor) {
        if win.len() == 1 {
            1.0f32
        } else {
            0.0f32
        }
    } else {
        -1.0f32
    };
    let my_vp = state.players[actor as usize].victory_points() as f32;
    let opp_vp = state.players[1 - (actor as usize)].victory_points() as f32;
    0.85 * outcome + 0.15 * ((my_vp - opp_vp) / 20.0).tanh()
}

fn log_softmax_and_probs(logits: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
    let log_sum = sum.ln();
    let log_p: Vec<f32> = logits.iter().map(|&x| (x - m) - log_sum).collect();
    for e in &mut exps {
        *e /= sum;
    }
    (log_p, exps)
}

fn sample_gumbel(rng: &mut GameRng) -> f32 {
    // Uniform u in (0, 1) using 30-bit integer draw
    let r = rng.randrange(1 << 30) as f64;
    let u = ((r + 0.5) / ((1u64 << 30) as f64)).clamp(1e-12, 1.0 - 1e-12);
    (-(-u.ln()).ln()) as f32
}

#[derive(Clone, Debug)]
pub struct SearchNode {
    pub state: GameState,
    pub actor: u8,
    pub options: Vec<ActionKey>,
    pub log_priors: Vec<f32>,
    pub priors: Vec<f32>,
    pub raw_value: f32,
    pub visit_counts: Vec<u32>,
    pub value_sums: Vec<f32>,
    pub children: Vec<Option<usize>>,
    pub total_visits: u32,
    pub history: Option<PublicHistoryTracker>,
}

impl SearchNode {
    pub fn new(state: GameState, options: Vec<ActionKey>, logits: &[f32], raw_value: f32) -> Self {
        Self::new_with_history(state, options, logits, raw_value, None)
    }

    pub fn new_with_history(
        state: GameState,
        options: Vec<ActionKey>,
        logits: &[f32],
        raw_value: f32,
        history: Option<PublicHistoryTracker>,
    ) -> Self {
        let actor = engine::to_move(&state);
        let (log_priors, priors) = log_softmax_and_probs(logits);
        let n = options.len();
        Self {
            state,
            actor,
            options,
            log_priors,
            priors,
            raw_value,
            visit_counts: vec![0; n],
            value_sums: vec![0.0; n],
            children: vec![None; n],
            total_visits: 0,
            history,
        }
    }

    #[inline]
    pub fn q_value(&self, idx: usize) -> f32 {
        let n = self.visit_counts[idx];
        if n == 0 {
            self.raw_value
        } else {
            self.value_sums[idx] / (n as f32)
        }
    }

    #[inline]
    pub fn max_child_visits(&self) -> u32 {
        self.visit_counts.iter().copied().max().unwrap_or(0)
    }

    /// Mixed value `v_mix` (Danihelka et al. Eq. 11) for unvisited action Q-completion.
    pub fn v_mix(&self) -> f32 {
        let mut p_visited = 0.0f32;
        let mut pq_sum = 0.0f32;
        for i in 0..self.options.len() {
            if self.visit_counts[i] > 0 {
                p_visited += self.priors[i];
                pq_sum += self.priors[i] * self.q_value(i);
            }
        }
        let n_sum = self.total_visits as f32;
        if p_visited <= 1e-8 || n_sum <= 0.0 {
            self.raw_value
        } else {
            (self.raw_value + (n_sum / p_visited) * pq_sum) / (1.0 + n_sum)
        }
    }

    /// Completed-Q vector rescaled to `[0, 1]` with configurable noise floor (DeepMind `mctx`
    /// `qtransform_completed_by_mix_value(..., rescale_values=True)`).
    pub fn completed_q_rescaled(&self, floor: f32) -> Vec<f32> {
        let v_mix = self.v_mix();
        let mut qs: Vec<f32> = (0..self.options.len())
            .map(|i| {
                if self.visit_counts[i] > 0 {
                    self.q_value(i)
                } else {
                    v_mix
                }
            })
            .collect();
        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &q in &qs {
            if q < q_min {
                q_min = q;
            }
            if q > q_max {
                q_max = q;
            }
        }
        let denom = (q_max - q_min).max(floor.max(1e-4));
        for q in &mut qs {
            *q = (*q - q_min) / denom;
        }
        qs
    }

    #[inline]
    pub fn sigma(&self, q_norm: f32, cfg: &GumbelConfig) -> f32 {
        (cfg.c_visit + (self.max_child_visits() as f32)) * cfg.c_scale * q_norm
    }

    /// Improved policy `pi_improved = softmax(log_prior + sigma(rescaled_completed_q))`.
    pub fn improved_policy(&self, cfg: &GumbelConfig) -> Vec<f32> {
        let qs = self.completed_q_rescaled(cfg.q_rescale_floor);
        let scores: Vec<f32> = (0..self.options.len())
            .map(|i| self.log_priors[i] + self.sigma(qs[i], cfg))
            .collect();
        let (_, probs) = log_softmax_and_probs(&scores);
        probs
    }

    /// Internal-node deterministic selection (Danihelka et al. Eq. 14).
    pub fn select_internal_edge(&self, cfg: &GumbelConfig) -> usize {
        let pi = self.improved_policy(cfg);
        let denom = 1.0 + (self.total_visits as f32);
        let mut best_i = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &p) in pi.iter().enumerate() {
            let sc = p - (self.visit_counts[i] as f32) / denom;
            if sc > best_score {
                best_score = sc;
                best_i = i;
            }
        }
        best_i
    }

    #[inline]
    pub fn record_visit(&mut self, edge_idx: usize, value_for_actor: f32) {
        self.visit_counts[edge_idx] += 1;
        self.value_sums[edge_idx] += value_for_actor;
        self.total_visits += 1;
    }
}

#[derive(Clone, Debug)]
pub struct GumbelResult {
    pub chosen_idx: usize,
    pub improved_policy: Vec<f32>,
    pub root_q: f32,
    pub root_raw_value: f32,
    pub sims_done: u32,
    pub is_full_search: bool,
    pub considered_cands: Vec<usize>,
}

enum PendingEval {
    Root,
    Leaf {
        path: Vec<(usize, usize)>,
        state: Box<GameState>,
        options: Vec<ActionKey>,
        passthroughs: usize,
        history: Option<Box<PublicHistoryTracker>>,
    },
}

pub struct WorldTree {
    pub root_state: GameState,
    pub nodes: Vec<SearchNode>,
    pending: Option<PendingEval>,
    round_done: bool,
}

/// Incremental Gumbel MCTS search (single-world `K=1` or synchronized multi-world `K>1`)
/// for ONE decision, stepped cleanly by an external batch evaluator.
pub struct GumbelSearch {
    cfg: GumbelConfig,
    root_options: Vec<ActionKey>,
    pub is_full_search: bool,
    pub budget: u32,
    pub sims_done: u32,
    pub worlds: Vec<WorldTree>,
    root_initialized: bool,
    // Root Sequential Halving state (shared across all K worlds)
    gumbels: Vec<f32>,
    initial_cands: Vec<usize>,
    active_cands: Vec<usize>,
    phase_visits_left: u32,
    phase_cursor: usize,
    phases_remaining: u32,
    done: bool,
    result: Option<GumbelResult>,
    root_history: Option<PublicHistoryTracker>,
}

impl GumbelSearch {
    fn compute_k_eff(num_worlds: usize, budget: u32, n_opts: usize) -> usize {
        if budget < 2 || n_opts <= 1 {
            1
        } else {
            // Guarantee >= 2 sims per world so multi-world search always compares >= 2 candidates
            num_worlds.max(1).min((budget as usize) / 2).max(1)
        }
    }

    fn build_from_parts(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: GumbelConfig,
        budget: u32,
        is_full_search: bool,
        rng: &mut GameRng,
        data: &GameData,
    ) -> Self {
        let actor = engine::to_move(true_state);
        let k_eff = Self::compute_k_eff(cfg.num_worlds, budget, root_options.len());
        let cap_per_world = ((budget as usize) / k_eff) + 2;

        // Sample `k_eff` independent 6-zone zero-leak determinized worlds BEFORE any simulation!
        let mut worlds = Vec::with_capacity(k_eff);
        for _ in 0..k_eff {
            let det_root = determinize::determinize(true_state, actor, rng, data);
            worlds.push(WorldTree {
                root_state: det_root,
                nodes: Vec::with_capacity(cap_per_world),
                pending: Some(PendingEval::Root),
                round_done: false,
            });
        }

        let n = root_options.len();
        let mut gumbels = vec![0.0f32; n];
        if cfg.add_gumbel_noise {
            let g_scale = if is_full_search {
                cfg.full_gumbel_scale.max(0.0)
            } else {
                cfg.fast_gumbel_scale.max(0.0)
            };
            if g_scale > 0.0 {
                for g in &mut gumbels {
                    *g = g_scale * sample_gumbel(rng);
                }
            }
        }

        Self {
            cfg,
            root_options,
            is_full_search,
            budget,
            sims_done: 0,
            worlds,
            root_initialized: false,
            gumbels,
            initial_cands: Vec::new(),
            active_cands: Vec::new(),
            phase_visits_left: 0,
            phase_cursor: 0,
            phases_remaining: 0,
            done: false,
            result: None,
            root_history: None,
        }
    }

    /// Attach the root `PublicHistoryTracker` so all internal Gumbel tree nodes and leaves
    /// dynamically advance public history along every tree edge and passthrough step (`RT-84`).
    pub fn set_root_history(&mut self, history: PublicHistoryTracker) {
        self.root_history = Some(history);
    }

    /// Start a zero-leak determinized Gumbel MCTS search from `true_state` for `actor`.
    pub fn start(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: GumbelConfig,
        rng: &mut GameRng,
        data: &GameData,
    ) -> Self {
        let strategic = true_state.stack.last().is_some_and(is_strategic_frame);
        let is_build = true_state
            .stack
            .last()
            .is_some_and(|f| matches!(f, Frame::ActBuild { .. }));
        // Preserve exact RNG draw order for K == 1 bit-parity:
        // determinize happens first inside `build_from_parts` when K==1 only if we draw `u` AFTER?
        // Wait: in original `start`, `determinize` was called BEFORE `u = rng.randrange(1 << 24)`.
        // Keep exact draw order when `num_worlds <= 1`!
        if cfg.num_worlds <= 1 {
            let actor = engine::to_move(true_state);
            let det_root = determinize::determinize(true_state, actor, rng, data);
            let u = (rng.randrange(1 << 24) as f32) / ((1u32 << 24) as f32);
            let eff_prob = if strategic || is_build {
                cfg.full_search_prob
            } else {
                cfg.full_search_prob * cfg.sub_search_prob_mult
            };
            let is_full_search = root_options.len() > 1 && (u < eff_prob);
            let budget = Self::select_budget(
                root_options.len(),
                strategic,
                is_build,
                is_full_search,
                &cfg,
            );
            let n = root_options.len();
            let mut gumbels = vec![0.0f32; n];
            if cfg.add_gumbel_noise {
                let g_scale = if is_full_search {
                    cfg.full_gumbel_scale.max(0.0)
                } else {
                    cfg.fast_gumbel_scale.max(0.0)
                };
                if g_scale > 0.0 {
                    for g in &mut gumbels {
                        *g = g_scale * sample_gumbel(rng);
                    }
                }
            }
            return Self {
                cfg,
                root_options,
                is_full_search,
                budget,
                sims_done: 0,
                worlds: vec![WorldTree {
                    root_state: det_root,
                    nodes: Vec::with_capacity((budget as usize) + 2),
                    pending: Some(PendingEval::Root),
                    round_done: false,
                }],
                root_initialized: false,
                gumbels,
                initial_cands: Vec::new(),
                active_cands: Vec::new(),
                phase_visits_left: 0,
                phase_cursor: 0,
                phases_remaining: 0,
                done: false,
                result: None,
                root_history: None,
            };
        }

        let u = (rng.randrange(1 << 24) as f32) / ((1u32 << 24) as f32);
        let eff_prob = if strategic || is_build {
            cfg.full_search_prob
        } else {
            cfg.full_search_prob * cfg.sub_search_prob_mult
        };
        let is_full_search = root_options.len() > 1 && (u < eff_prob);
        let budget = Self::select_budget(
            root_options.len(),
            strategic,
            is_build,
            is_full_search,
            &cfg,
        );
        Self::build_from_parts(
            true_state,
            root_options,
            cfg,
            budget,
            is_full_search,
            rng,
            data,
        )
    }

    #[inline]
    fn select_budget(
        n_opts: usize,
        strategic: bool,
        is_build: bool,
        is_full_search: bool,
        cfg: &GumbelConfig,
    ) -> u32 {
        if n_opts <= 1 {
            0
        } else if strategic {
            if is_full_search {
                cfg.full_sims_strategic
            } else {
                cfg.fast_sims_strategic
            }
        } else if is_build {
            if is_full_search {
                cfg.full_sims_build
            } else {
                cfg.fast_sims_sub
            }
        } else if is_full_search {
            cfg.sub_sims
        } else {
            cfg.fast_sims_sub
        }
    }

    /// Start with an explicit forced budget (useful for deterministic eval & unit tests).
    pub fn start_with_budget(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: GumbelConfig,
        budget: u32,
        is_full_search: bool,
        rng: &mut GameRng,
        data: &GameData,
    ) -> Self {
        let mut cfg_adj = cfg;
        cfg_adj.full_search_prob = if is_full_search { 1.0 } else { 0.0 };
        if cfg_adj.num_worlds <= 1 {
            let mut s = Self::start(true_state, root_options, cfg_adj, rng, data);
            s.budget = budget;
            s.is_full_search = is_full_search;
            return s;
        }
        Self::build_from_parts(
            true_state,
            root_options,
            cfg_adj,
            budget,
            is_full_search,
            rng,
            data,
        )
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn num_worlds(&self) -> usize {
        self.worlds.len()
    }

    pub fn take_result(&mut self) -> Option<GumbelResult> {
        self.result.take()
    }

    /// Borrow ALL currently pending `(world_idx, state, options)` items across active worlds.
    pub fn pending_evals(&self) -> Vec<(usize, &GameState, &[ActionKey])> {
        let mut out = Vec::with_capacity(self.worlds.len());
        for (wi, wt) in self.worlds.iter().enumerate() {
            match &wt.pending {
                Some(PendingEval::Root) => {
                    out.push((wi, &wt.root_state, self.root_options.as_slice()));
                }
                Some(PendingEval::Leaf { state, options, .. }) => {
                    out.push((wi, state.as_ref(), options.as_slice()));
                }
                None => {}
            }
        }
        out
    }

    /// Borrow ALL currently pending `(world_idx, state, options, opt_history)` items across
    /// active worlds so tree leaves are encoded with dynamically advanced `PublicHistoryTracker`.
    pub fn pending_evals_with_history(
        &self,
    ) -> Vec<(usize, &GameState, &[ActionKey], Option<&PublicHistoryTracker>)> {
        let mut out = Vec::with_capacity(self.worlds.len());
        for (wi, wt) in self.worlds.iter().enumerate() {
            match &wt.pending {
                Some(PendingEval::Root) => {
                    out.push((
                        wi,
                        &wt.root_state,
                        self.root_options.as_slice(),
                        self.root_history.as_ref(),
                    ));
                }
                Some(PendingEval::Leaf {
                    state,
                    options,
                    history,
                    ..
                }) => {
                    out.push((
                        wi,
                        state.as_ref(),
                        options.as_slice(),
                        history.as_deref().or(self.root_history.as_ref()),
                    ));
                }
                None => {}
            }
        }
        out
    }

    /// Borrow the first pending `(state, options)` (backward-compatible single-item accessor).
    pub fn pending_eval(&self) -> Option<(&GameState, &[ActionKey])> {
        for wt in &self.worlds {
            match &wt.pending {
                Some(PendingEval::Root) => {
                    return Some((&wt.root_state, self.root_options.as_slice()))
                }
                Some(PendingEval::Leaf { state, options, .. }) => {
                    return Some((state, options.as_slice()))
                }
                None => {}
            }
        }
        None
    }

    /// Deliver `(logits, raw_value)` for the first pending world (backward-compatible accessor).
    pub fn apply_eval(&mut self, logits: &[f32], raw_value: f32, data: &GameData) {
        let wi = self
            .worlds
            .iter()
            .position(|wt| wt.pending.is_some())
            .expect("apply_eval with no pending eval");
        self.apply_eval_world(wi, logits, raw_value, data);
    }

    /// Deliver `(logits, raw_value)` for a specific `world_idx`, advancing synchronized
    /// multi-world rounds once all `K` worlds finish their current round.
    pub fn apply_eval_world(
        &mut self,
        world_idx: usize,
        logits: &[f32],
        raw_value: f32,
        data: &GameData,
    ) {
        let ev = self.worlds[world_idx]
            .pending
            .take()
            .expect("apply_eval_world with no pending eval");
        match ev {
            PendingEval::Root => {
                let root = SearchNode::new_with_history(
                    self.worlds[world_idx].root_state.clone(),
                    self.root_options.clone(),
                    logits,
                    raw_value,
                    self.root_history.clone(),
                );
                self.worlds[world_idx].nodes.push(root);
                self.worlds[world_idx].round_done = true;

                if self.worlds.iter().all(|wt| wt.round_done) {
                    self.finish_root_init(data);
                }
            }
            PendingEval::Leaf {
                path,
                mut state,
                options,
                passthroughs,
                mut history,
            } => {
                let is_compressible = state.stack.last().is_some_and(|f| {
                    !is_strategic_frame(f) && !matches!(f, Frame::ActBuild { .. })
                });
                let (_, probs) = log_softmax_and_probs(logits);
                let (best_i, max_p) = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(i, &p)| (i, p))
                    .unwrap_or((0, 0.0));

                if is_compressible
                    && max_p >= self.cfg.passthrough_prob_thresh
                    && passthroughs < self.cfg.max_passthrough_steps
                {
                    if let Some(ref mut hist) = history {
                        let actor = engine::to_move(&state);
                        let snap = PublicPreSnap::capture(&state, actor);
                        engine::step_trusted(&mut state, &options[best_i], data);
                        hist.record_public_action_snap(actor, &snap, &options[best_i], &state, data);
                    } else {
                        engine::step_trusted(&mut state, &options[best_i], data);
                    }
                    let next_opts = advance_forced_with_history(
                        &mut state,
                        history.as_deref_mut(),
                        data,
                    );
                    if state.over || next_opts.is_empty() {
                        let parent_actor =
                            self.worlds[world_idx].nodes[path.last().unwrap().0].actor;
                        let tv = terminal_value_for_actor(&state, parent_actor);
                        Self::backup_world(
                            &mut self.worlds[world_idx].nodes,
                            &path,
                            tv,
                            parent_actor,
                        );
                        self.worlds[world_idx].round_done = true;
                        self.sims_done += 1;
                    } else {
                        self.worlds[world_idx].pending = Some(PendingEval::Leaf {
                            path,
                            state,
                            options: next_opts,
                            passthroughs: passthroughs + 1,
                            history,
                        });
                        return;
                    }
                } else {
                    let leaf_actor = engine::to_move(&state);
                    let new_id = self.worlds[world_idx].nodes.len();
                    let node = SearchNode::new_with_history(
                        *state,
                        options,
                        logits,
                        raw_value,
                        history.map(|b| *b),
                    );
                    self.worlds[world_idx].nodes.push(node);
                    let (parent_id, edge_idx) = *path.last().unwrap();
                    self.worlds[world_idx].nodes[parent_id].children[edge_idx] = Some(new_id);
                    Self::backup_world(
                        &mut self.worlds[world_idx].nodes,
                        &path,
                        raw_value,
                        leaf_actor,
                    );
                    self.worlds[world_idx].round_done = true;
                    self.sims_done += 1;
                }

                if self.worlds.iter().all(|wt| wt.round_done) {
                    self.schedule_next_round(data);
                }
            }
        }
    }

    fn pooled_log_priors_and_probs(&self) -> (Vec<f32>, Vec<f32>) {
        if self.worlds.len() == 1 {
            let r = &self.worlds[0].nodes[0];
            return (r.log_priors.clone(), r.priors.clone());
        }
        let n = self.root_options.len();
        let inv_k = 1.0 / (self.worlds.len() as f32);
        let mut avg = vec![0.0f32; n];
        for wt in &self.worlds {
            for (a, &lp) in avg.iter_mut().zip(&wt.nodes[0].log_priors) {
                *a += lp * inv_k;
            }
        }
        log_softmax_and_probs(&avg)
    }

    /// Control-variate pooled Completed-Q across all `K` worlds:
    ///   Q_bar(a) = (1/K) * sum_w (Q_w(a) if N_w(a)>0 else v_mix_w)
    /// Per-world luck offsets cancel identically in `Q_bar(a) - Q_bar(b)`!
    /// Reduces bit-identically to single-world `SearchNode::completed_q_rescaled` when `K == 1`.
    fn pooled_completed_q_rescaled(&self) -> (Vec<f32>, f32, u32) {
        if self.worlds.len() == 1 {
            let r = &self.worlds[0].nodes[0];
            return (
                r.completed_q_rescaled(self.cfg.q_rescale_floor),
                r.v_mix(),
                r.max_child_visits(),
            );
        }
        let n = self.root_options.len();
        let inv_k = 1.0 / (self.worlds.len() as f32);
        let mut q_bar = vec![0.0f32; n];
        let mut v_mix_bar = 0.0f32;
        let mut visit_sum = vec![0u32; n];
        for wt in &self.worlds {
            let r = &wt.nodes[0];
            let vm = r.v_mix();
            v_mix_bar += vm * inv_k;
            for i in 0..n {
                let qi = if r.visit_counts[i] > 0 {
                    r.q_value(i)
                } else {
                    vm
                };
                q_bar[i] += qi * inv_k;
                visit_sum[i] += r.visit_counts[i];
            }
        }
        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &q in &q_bar {
            if q < q_min {
                q_min = q;
            }
            if q > q_max {
                q_max = q;
            }
        }
        let denom = (q_max - q_min).max(self.cfg.q_rescale_floor.max(1e-4));
        for q in &mut q_bar {
            *q = (*q - q_min) / denom;
        }
        let k_w = self.worlds.len().max(1) as u32;
        let max_n = visit_sum.iter().copied().max().unwrap_or(0) / k_w;
        (q_bar, v_mix_bar, max_n)
    }

    #[inline]
    fn pooled_sigma(&self, q_norm: f32, max_n: u32) -> f32 {
        (self.cfg.c_visit + (max_n as f32)) * self.cfg.c_scale * q_norm
    }

    fn finish_root_init(&mut self, data: &GameData) {
        self.root_initialized = true;
        let (log_priors, priors) = self.pooled_log_priors_and_probs();
        let mean_raw_val: f32 = self
            .worlds
            .iter()
            .map(|wt| wt.nodes[0].raw_value)
            .sum::<f32>()
            / (self.worlds.len().max(1) as f32);
        let is_build = matches!(
            self.worlds[0].nodes[0].state.stack.last(),
            Some(Frame::ActBuild { .. })
        );
        let is_strat = self.worlds[0].nodes[0]
            .state
            .stack
            .last()
            .is_some_and(is_strategic_frame);
        let max_p = priors.iter().copied().fold(0.0f32, f32::max);

        // Fast exit ONLY for non-full-search high-confidence execution frames or budget == 0
        if self.budget == 0
            || (!self.is_full_search
                && !is_strat
                && !is_build
                && max_p >= self.cfg.passthrough_prob_thresh)
        {
            let chosen_idx = if self.cfg.add_gumbel_noise {
                (0..log_priors.len())
                    .max_by(|&a, &b| {
                        let sa = self.gumbels[a] + log_priors[a];
                        let sb = self.gumbels[b] + log_priors[b];
                        sa.total_cmp(&sb).then_with(|| b.cmp(&a))
                    })
                    .unwrap_or(0)
            } else {
                (0..priors.len())
                    .max_by(|&a, &b| priors[a].total_cmp(&priors[b]).then_with(|| b.cmp(&a)))
                    .unwrap_or(0)
            };
            self.result = Some(GumbelResult {
                chosen_idx,
                improved_policy: priors,
                root_q: mean_raw_val,
                root_raw_value: mean_raw_val,
                sims_done: 0,
                is_full_search: false,
                considered_cands: vec![chosen_idx],
            });
            self.done = true;
            return;
        }

        // Construct shared root candidate pool (13-bucket stratified Gumbel-Top-k for `act_build`!)
        let gumbel_scores: Vec<f32> = (0..self.root_options.len())
            .map(|i| self.gumbels[i] + log_priors[i])
            .collect();
        let k_w = self.worlds.len().max(1);
        let budget_per_world = ((self.budget as usize) / k_w).max(1);
        let active: Vec<usize> = if is_build {
            stratified_build_candidates(
                &self.root_options,
                &gumbel_scores,
                self.cfg.build_per_bucket_k,
                self.cfg.build_max_cands.min(budget_per_world),
            )
        } else {
            let mut all: Vec<usize> = (0..self.root_options.len()).collect();
            all.sort_by(|&a, &b| {
                gumbel_scores[b]
                    .total_cmp(&gumbel_scores[a])
                    .then_with(|| a.cmp(&b))
            });
            all.truncate(
                self.cfg
                    .max_considered_actions
                    .min(budget_per_world)
                    .min(all.len()),
            );
            all
        };

        let m = active.len();
        let phases = if m <= 1 {
            1
        } else {
            (m as f32).log2().ceil().max(1.0) as u32
        };
        self.initial_cands = active.clone();
        self.active_cands = active;
        self.phases_remaining = phases;
        self.phase_cursor = 0;
        self.phase_visits_left = self.compute_phase_visits();
        self.schedule_next_round(data);
    }

    fn compute_phase_visits(&self) -> u32 {
        let k_w = self.worlds.len().max(1) as u32;
        let rem_rounds = self.budget.saturating_sub(self.sims_done) / k_w;
        let m = self.active_cands.len().max(1) as u32;
        let ph = self.phases_remaining.max(1);
        (rem_rounds / (ph * m)).max(1)
    }

    fn next_root_action(&mut self) -> usize {
        if self.active_cands.len() <= 1 {
            return self.active_cands.first().copied().unwrap_or(0);
        }
        // Perform Pooled Multi-World Sequential Halving AFTER all previous-phase visits complete!
        if self.phase_visits_left == 0 && self.active_cands.len() > 1 {
            let (log_priors, _) = self.pooled_log_priors_and_probs();
            let (qs, _, max_n) = self.pooled_completed_q_rescaled();
            let cfg = self.cfg;
            let gumbels = &self.gumbels;
            self.active_cands.sort_by(|&a, &b| {
                let sa = gumbels[a]
                    + log_priors[a]
                    + (cfg.c_visit + (max_n as f32)) * cfg.c_scale * qs[a];
                let sb = gumbels[b]
                    + log_priors[b]
                    + (cfg.c_visit + (max_n as f32)) * cfg.c_scale * qs[b];
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            let next_len = self.active_cands.len().div_ceil(2).max(1);
            self.active_cands.truncate(next_len);
            self.phases_remaining = self.phases_remaining.saturating_sub(1).max(1);
            self.phase_cursor = 0;
            self.phase_visits_left = self.compute_phase_visits();
        }
        let chosen = self.active_cands[self.phase_cursor];
        self.phase_cursor += 1;
        if self.phase_cursor >= self.active_cands.len() {
            self.phase_cursor = 0;
            self.phase_visits_left = self.phase_visits_left.saturating_sub(1);
        }
        chosen
    }

    fn schedule_next_round(&mut self, data: &GameData) {
        let k_w = self.worlds.len().max(1) as u32;
        loop {
            if self.sims_done + k_w > self.budget {
                self.finalize();
                return;
            }
            let root_edge = self.next_root_action();
            let mut any_pending = false;

            for w in 0..self.worlds.len() {
                self.worlds[w].round_done = false;
                let mut path: Vec<(usize, usize)> = Vec::with_capacity(8);
                let mut cur_id = 0usize;
                let mut edge = root_edge;

                loop {
                    path.push((cur_id, edge));
                    if let Some(child_id) = self.worlds[w].nodes[cur_id].children[edge] {
                        cur_id = child_id;
                        edge = self.worlds[w].nodes[cur_id].select_internal_edge(&self.cfg);
                    } else {
                        break;
                    }
                }

                let (parent_id, edge_idx) = *path.last().unwrap();
                let parent_actor = self.worlds[w].nodes[parent_id].actor;
                let mut next_state = self.worlds[w].nodes[parent_id].state.clone();
                let chosen_opt = self.worlds[w].nodes[parent_id].options[edge_idx].clone();
                let mut next_hist = self.worlds[w].nodes[parent_id]
                    .history
                    .clone()
                    .map(Box::new);
                if let Some(ref mut hist) = next_hist {
                    let snap = PublicPreSnap::capture(&next_state, parent_actor);
                    engine::step_trusted(&mut next_state, &chosen_opt, data);
                    hist.record_public_action_snap(parent_actor, &snap, &chosen_opt, &next_state, data);
                } else {
                    engine::step_trusted(&mut next_state, &chosen_opt, data);
                }
                let next_opts = advance_forced_with_history(
                    &mut next_state,
                    next_hist.as_deref_mut(),
                    data,
                );

                if next_state.over || next_opts.is_empty() {
                    let tv = terminal_value_for_actor(&next_state, parent_actor);
                    Self::backup_world(&mut self.worlds[w].nodes, &path, tv, parent_actor);
                    self.worlds[w].round_done = true;
                    self.sims_done += 1;
                } else {
                    self.worlds[w].pending = Some(PendingEval::Leaf {
                        path,
                        state: Box::new(next_state),
                        options: next_opts,
                        passthroughs: 0,
                        history: next_hist,
                    });
                    any_pending = true;
                }
            }

            if any_pending {
                return;
            }
        }
    }

    /// Strict perspective backup on one world tree: negate ONLY when `cur_actor != parent_actor`!
    pub fn backup_world(
        nodes: &mut [SearchNode],
        path: &[(usize, usize)],
        leaf_val: f32,
        leaf_actor: u8,
    ) {
        let mut cur_val = leaf_val;
        let mut cur_actor = leaf_actor;
        for &(node_id, edge_idx) in path.iter().rev() {
            let parent_actor = nodes[node_id].actor;
            if cur_actor != parent_actor {
                cur_val = -cur_val;
                cur_actor = parent_actor;
            }
            nodes[node_id].record_visit(edge_idx, cur_val);
        }
    }

    /// Convenience backup helper targeting world 0 (used by unit tests).
    pub fn backup(&mut self, path: &[(usize, usize)], leaf_val: f32, leaf_actor: u8) {
        Self::backup_world(&mut self.worlds[0].nodes, path, leaf_val, leaf_actor);
    }

    fn finalize(&mut self) {
        let (log_priors, _) = self.pooled_log_priors_and_probs();
        let (qs, v_mix_bar, max_n) = self.pooled_completed_q_rescaled();
        let scores: Vec<f32> = (0..self.root_options.len())
            .map(|i| log_priors[i] + self.pooled_sigma(qs[i], max_n))
            .collect();
        let (_, improved_policy) = log_softmax_and_probs(&scores);

        let chosen_idx = self
            .active_cands
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = self.gumbels[a] + log_priors[a] + self.pooled_sigma(qs[a], max_n);
                let sb = self.gumbels[b] + log_priors[b] + self.pooled_sigma(qs[b], max_n);
                sa.total_cmp(&sb).then_with(|| b.cmp(&a))
            })
            .unwrap_or(0);

        let k_f = self.worlds.len().max(1) as f32;
        let root_q: f32 = self
            .worlds
            .iter()
            .map(|wt| {
                let r = &wt.nodes[0];
                if r.visit_counts[chosen_idx] > 0 {
                    r.q_value(chosen_idx)
                } else {
                    r.v_mix()
                }
            })
            .sum::<f32>()
            / k_f;
        let root_raw_value: f32 = self
            .worlds
            .iter()
            .map(|wt| wt.nodes[0].raw_value)
            .sum::<f32>()
            / k_f;
        let _ = v_mix_bar;

        self.result = Some(GumbelResult {
            chosen_idx,
            improved_policy,
            root_q,
            root_raw_value,
            sims_done: self.sims_done,
            is_full_search: self.is_full_search,
            considered_cands: self.initial_cands.clone(),
        });
        self.done = true;
    }
}
