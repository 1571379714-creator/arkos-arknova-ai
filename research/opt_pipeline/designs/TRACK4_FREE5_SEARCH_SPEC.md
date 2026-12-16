# Track #4 Companion Spec (`M4-Free5`): Rust Per-Slot Curriculum, `MacroSearch` Force-Expand-All-5 Upgrades & Upgrade-Frame-Only Unbiased ExIt

> **Status**: Design Spec (Ready for Red-Team Audit; strictly zero repo edits / zero GPU touch)  
> **Owner**: `engine-search-audit`  
> **Companion Training Spec**: `designs/TRACK4_M4_FREE5_SPEC.md` (`train-arch-audit`, `#147`)  
> **Built Strictly On**:
> - Live A100 `Step 0 / G2d` verified `MacroSearch v4.2/v4.3` (`cuda_graph_policy=True`: `46.22 s/g` 2-seat mirror, `9,305.4 NN/dec`, `100%` graph hits, `0/100` Oracle diff, `0` clippy warnings, `#127/#128`)
> - Live A100 Track #4 Stage A1/A2 breakthrough (`#146`: `forbid=build` specialist ALREADY `55.0% (+3.20 VP)` on `plan3a` before ever seeing `Build II`, and `52.6%–57.6%` live vs `M4 3B` in Stage A2!)
> - Live A100 `W2@1w` Probe (`#142`: `mean_dQ = -0.2804 ± 0.0160 (-4.49 VP)`, `SKIP_TIER2_STAY_WITH_UPGRADES`)

---

## 0. Cross-System Design Goals & Shared ABI Summary

Upgrading Track #4 from rigid Turn-0 binary specialists (`E_B` vs `E_S`) to **`M4-Free5` (True Real-Time Full 5-Choose-≤4 Free-Order Upgrade Policy)** requires three tightly coupled, minimal-surface Rust & Search components with **zero `GameState` / Oracle / `v18` schema breakage**:

| Component | Target Files (Staged Only After `[M4-FREE5-SPEC-APPROVED]`) | Est. Delta | Default Behavior | Core Purpose |
|---|---|---:|---|---|
| **§1. Per-Slot Stochastic Upgrade Curriculum** | `crates/arknova-search/src/ppo_env.rs`, `eval_match.rs`, `crates/arknova-py/src/ppo_bindings.rs` (+ `search_bindings.rs` for `AuditSeatStats.first_upg_taken`) | ~55 LOC Rust + ~30 LOC PyO3 | **OFF** (`p_drop1=[0;5], p_first_upg=[0;5]`, `0` overhead) | Deterministic reset-time per-seat `(forbid_mask, first_upg)` sampling + `InitialEncodeMeta` / `StepMeta` / `BootstrapMeta` emission + unified `AuditSeatStats.first_upg_taken` telemetry |
| **§2. `MacroSearch` Force-Expand-All-5 Upgrades** | `crates/arknova-search/src/macro_search.rs`, `crates/arknova-py/src/search_bindings.rs`, `python/search/run_macro_bench.py` | ~40 LOC Rust + ~8 LOC Py | **OFF** (`force_expand_all_upgrades=false`) | Bypass `skip_p1_thresh`, `min_cand_prob`, `max_cands` on `Frame::Upgrade` / `UpgradeOrWorker` (`<= 6` options, `+4.4%–6.1%` cost on `Gen4_Titan`) so search ALWAYS evaluates all legal upgrades via 16-ply Paired-CRN rollouts |
| **§3. Upgrade-Frame-Only Unbiased ExIt** | `macro_search.rs` (upgrade-only collector mode + Q-vector capture) + `track4_multi/distill_upgrade_exit.py` | ~85 LOC Rust + ~320 LOC Py | Opt-in offline collector & distiller | Collect `12k–16k` unbiased equal-`K=32` complete Upgrade Q-vectors in `40–60 min` A100 (`~15×` faster than full `Gen4_Titan`) & distill strictly on Upgrade frames with `w=1.0` + non-upgrade `MMD k3 / KL` anchor |

---

## 1. Rust `PpoVecEnv` Per-Slot Stochastic Upgrade Curriculum (`ppo_env.rs` + `ppo_bindings.rs`)

### 1.1 Canonical Bit Layout (100% Locked Across Core, Encode, PPO & Audit)

Verified directly against `arknova-core::ids::ActionKind::ALL` (`ids.rs:64-70`), `eval_ladder.py:844-849`, `train_ppo.py:1810-1837`, and live Stage A1 telemetry (`stage_a1/metrics.jsonl`: `forbid=build` yields `upgrade_rates = [1.0, 0.0, 1.0, 1.0, 0.931]`, `up_sponsors = 0.931`):

| Bit | Mask (`u8`) | `ActionKind` | `encode.ACTION_WORD_IDS` Index | Stage A1 (`forbid=build`) |
|---:|---:|---|---:|---:|
| `0` | `0x01` (`1 << 0`) | `animals` (`An`) | `0` | `1.000` |
| `1` | `0x02` (`1 << 1`) | `build` (`Bu`) | `1` | **`0.000`** |
| `2` | `0x04` (`1 << 2`) | `cards` (`Ca`) | `2` | `1.000` |
| `3` | `0x08` (`1 << 3`) | `association` (`As`) | `3` | `0.999` |
| `4` | `0x10` (`1 << 4`) | `sponsors` (`Sp`) | `4` | **`0.931`** |

**Representation Choice — 5-Bit Bitmasks (`u8`) for BOTH `forbid_mask` AND `first_upg`**:
- **`seat_forbid_mask: [u8; 2]`**: bit `a` set (`(m >> a) & 1 == 1`) forbids `ActionKey::Upgrade(ActionKind::ALL[a])` for that seat for the entire episode. `0x00` = no forbid. Under Drop-1 curriculum, `m.count_ones() <= 1`.
- **`seat_first_upg: [u8; 2]`**: bit `a` set (`1 << a`) forces `ActionKey::Upgrade(ActionKind::ALL[a])` as that seat's **1st upgrade** (active **ONLY** while `player.upgrade_count() == 0`). `0x00` = no 1st-upgrade constraint.
- **Disjointness Invariant**: Every curriculum draw produces one of three mutually exclusive regimes:
  1. **`FREE`**: `(forbid = 0x00, first_upg = 0x00)` with probability $p_{\text{free}} = 1 - \sum_{a=0}^4 p_{\text{drop1}}[a] - \sum_{a=0}^4 p_{\text{first\_upg}}[a]$.
  2. **`Drop-1(a)`**: `(forbid = 1 << a, first_upg = 0x00)` with probability $p_{\text{drop1}}[a]$ (Phase 1 default: `0.10` each → `50%` total).
  3. **`First-Upg(a)`**: `(forbid = 0x00, first_upg = 1 << a)` with probability $p_{\text{first\_upg}}[a]$ (Phase 1 default: `0.03` each → `15%` total).
  - Thus `forbid & first_upg == 0` ALWAYS, and `is_free = (forbid == 0) & (first_upg == 0)`.
- **Why bitmask `u8` (instead of sentinel `255`) for `first_upg`?**
  - Zero branching in Python/PyTorch: `((u8_t[:, None] >> _SHIFT_5) & 1).to(torch.bool)` converts BOTH `slot_forbid_mask` and `slot_first_upg` identically into `[B, 5]` tensors (`row_forbid_mask`, `row_first_upg_mask`) matching `#147`!

### 1.2 Critical Design Protection: Per-Seat `[u8; 2]` Sampling & Anti-Value-Contamination Emission

**Red-Team Hazard (`#149` Check #2 — Value Contamination Between SelfPlay & VsOpponent)**:
Suppose a learner plays an episode with `forbid = Animals` (`0x01`):
- Against a `FREE` frozen `M4 3B` opponent (`VsOpponent`), true EV from Turn 0 is deeply negative (e.g. `~ -0.50`).
- Against another `forbid = Animals` seat (`SelfPlay` with shared slot mask), true EV from Turn 0 is `0.00`!
If `PpoVecEnv` only emitted the acting player's mask (or forced both `SelfPlay` seats to share one mask without exposing opponent's curriculum), `V_world` / `V_obs` would receive **contradictory value targets** (`-0.50` vs `0.00`) from identical input features!

**Exact Rust Solution (4 bytes per `PpoSlot`, ZERO `GameState` impact)**:
1. **`PpoEnvConfig` additions (`ppo_env.rs:29-65`)**:
   ```rust
   /// Per-episode stochastic Drop-1 upgrade forbid probabilities `[An, Bu, Ca, As, Sp]`.
   /// All-zero (default) disables curriculum emission completely (zero runtime overhead!).
   pub curriculum_p_drop1: [f32; 5],
   /// Per-episode stochastic 1st-upgrade force probabilities `[An, Bu, Ca, As, Sp]`.
   pub curriculum_p_first_upg: [f32; 5],
   /// If `false` (default), SelfPlay samples Seat 0 & Seat 1 independently (natural cross-archetype
   /// sparring: `forbid=Bu` vs `FREE` vs `forbid=Ca`!). If `true`, SelfPlay mirrors Seat 0 onto Seat 1.
   pub curriculum_mirror_sp: bool,
   /// Latched `true` once curriculum is ever configured on this env so Phase-2 annealing to
   /// all-zero `(0, 0)` keeps emitting zeroed metadata arrays without Python key-presence flicker!
   pub emit_curriculum_meta: bool,
   ```
   - **Zero-overhead default**: Standard runs (`emit_curriculum_meta == false` and all probs `0.0`) allocate `None` in `InitialEncodeMeta`, `BootstrapMeta`, and `StepMeta` — **0 bytes, 0 allocations, 0 Python dict keys, 100% backward-compatible!**
   - **Zero-flicker Phase-2 annealing**: When a `M4-Free5` run passes `emit_curriculum_meta=true` (or non-zero initial probs), live annealing via `set_upgrade_curriculum([0; 5], [0; 5], immediate=false)` transitions smoothly to `100% FREE` `(0x00, 0x00)` while preserving identical `StepMeta` dict schema across updates!

2. **Deterministic Per-Seat Sampling on `PpoSlot::new()` and `PpoSlot::reset_game()` (`ppo_env.rs:528, 624`)**:
   - Uses existing `PpoSlot::mix_u64` (`ppo_env.rs:445`) with independent salts — **NEVER touches `GameState.rng`**, preserving **100% exact deal/shuffle determinism and 90/90 Oracle `0.0` parity**!
   ```rust
   #[inline]
   fn sample_one_seat_curriculum(
       base_seed: u64,
       slot_id: usize,
       game_seq: u64,
       seat: u8,
       p_drop1: &[f32; 5],
       p_first_upg: &[f32; 5],
   ) -> (u8, u8) {
       let h = Self::mix_u64(
           base_seed
               ^ ((slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
               ^ (game_seq.wrapping_mul(0x6C62_272E_07BB_0142))
               ^ ((seat as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
               ^ 0xF5EE_5005_C0DE_1234,
       );
       let u = ((h >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)); // uniform [0, 1)
       let mut acc = 0.0f32;
       for a in 0..5 {
           acc += p_drop1[a];
           if u < acc {
               return (1u8 << a, 0u8);
           }
       }
       for a in 0..5 {
           acc += p_first_upg[a];
           if u < acc {
               return (0u8, 1u8 << a);
           }
       }
       (0u8, 0u8) // FREE
   }

   #[inline]
   fn sample_slot_curriculum(
       slot_id: usize,
       game_seq: u64,
       mode: SlotMode,
       cfg: &PpoEnvConfig,
   ) -> ([u8; 2], [u8; 2]) {
       if !cfg.emit_curriculum_meta {
           return ([0, 0], [0, 0]);
       }
       match mode {
           SlotMode::SelfPlay => {
               let (f0, u0) = Self::sample_one_seat_curriculum(
                   cfg.base_seed, slot_id, game_seq, 0, &cfg.curriculum_p_drop1, &cfg.curriculum_p_first_upg,
               );
               let (f1, u1) = if cfg.curriculum_mirror_sp {
                   (f0, u0)
               } else {
                   Self::sample_one_seat_curriculum(
                       cfg.base_seed, slot_id, game_seq, 1, &cfg.curriculum_p_drop1, &cfg.curriculum_p_first_upg,
                   )
               };
               ([f0, f1], [u0, u1])
           }
           SlotMode::VsOpponent { learner_seat, .. } => {
               // Opponent seat is ALWAYS strictly FREE `(0, 0)` (frozen M4 3B / E_S never masked!).
               let (fl, ul) = Self::sample_one_seat_curriculum(
                   cfg.base_seed, slot_id, game_seq, learner_seat, &cfg.curriculum_p_drop1, &cfg.curriculum_p_first_upg,
               );
               if learner_seat == 0 {
                   ([fl, 0], [ul, 0])
               } else {
                   ([0, fl], [0, ul])
               }
           }
       }
   }
   ```
   - **Reset Ordering & Live Annealing Method (`PpoVecEnv::set_upgrade_curriculum`)**:
     - Inside `PpoSlot::reset_game()` (`ppo_env.rs:624-652`), `sample_slot_curriculum(self.slot_id, self.game_seq, self.mode, cfg)` MUST run **strictly AFTER** `self.next_mode.take()` / `VsOpponent` seat alternation (`lines 627-639`) and **strictly AFTER** `push_audit()` (`lines 728/746/819/841`) — guaranteeing (a) completed games record their true episode curriculum in `PpoAuditGame` and (b) slots transitioning `SelfPlay -> VsOpponent` on reset immediately lock the new opponent seat to `(0, 0)`!
     ```rust
     pub fn set_upgrade_curriculum(
         &mut self,
         p_drop1: [f32; 5],
         p_first_upg: [f32; 5],
         immediate: bool,
     ) -> Result<(), PpoError>
     ```
     - Strictly validates all 10 probabilities are finite, `>= 0.0`, and `sum(p_drop1) + sum(p_first_upg) <= 1.0 + 1e-5` (returns `PyValueError` otherwise).
     - `immediate=false` (**mandatory default during Phase 1 → Phase 2 annealing**): updates `self.cfg.curriculum_p_*` ONLY so in-flight episodes finish under their original episode-constant curriculum (zero mid-episode GAE discontinuity!), and every subsequent `reset_game()` draws from the new annealed probabilities!
     - `immediate=true` (for unit tests / clean phase transitions right before `encode_initial_into`): immediately re-samples all slots (`game_seq` unchanged or bumped with salt).

3. **Exact Metadata Emission Across ALL 3 Encoding Entrypoints (Preventing Bootstrap & Overflow Bugs!)**:
   When `cfg.emit_curriculum_meta == true`, emit **4 compact `u8` arrays** (each `1 byte/row`, `< 8 KB` total for `n_envs = 2048`!) aligned to `actor = engine::to_move(&s.state)` in ALL THREE structs:

   | Rust Struct / PyDict Location | Keys Emitted (`u8` 1D NumPy arrays) | Indexed By |
   |---|---|---|
   | **`InitialEncodeMeta`** (`encode_initial_into` dict) | `slot_forbid_mask`, `slot_first_upg`, `opp_forbid_mask`, `opp_first_upg` | `learner_slots` (`len = n_l`, `my = seat[actor]`, `opp = seat[1-actor]`) |
   | **`StepMeta.next`** (`step_and_encode_*` `meta["next"]`) | `slot_forbid_mask`, `slot_first_upg`, `opp_forbid_mask`, `opp_first_upg` | `learner_slots` (`len = n_l`, **saved inside `pending_overflow_meta` on `BufferTooSmall` retry — 100% idempotent!**) |
   | **`BootstrapMeta`** (`encode_all_for_bootstrap_into` dict) | `slot_forbid_mask`, `slot_first_upg`, `opp_forbid_mask`, `opp_first_upg` | ALL `0..n_envs` slots (`len = n_envs`, `my = seat[actor]`, `opp = seat[1-actor]`) — **eliminates `horizon=32` `V_world(S_T)` bootstrap curriculum mismatch!** |

   - **Episode-Reset Safety Inside `horizon=32` Rollouts**: Because `PpoSlot::step_one()` calls `self.reset_game(cfg, data)` BEFORE `assemble_step_meta()` populates `StepMeta.next`, any slot that terminates or truncates on step `t` immediately emits its **newly sampled next episode's** `(slot_forbid_mask, slot_first_upg, opp_forbid_mask, opp_first_upg)` in `meta["next"]` for step `t+1`, while `train_ppo.py`'s rollout buffer retains step `t`'s pre-reset masks for exact PPO `forward_train` ratio parity (`new_logp == old_logp`, `ratio == 1.0`)!

4. **Unified Zero-Cost Diagnostic Telemetry on `AuditSeatStats` & `PpoAuditGame` (`eval_match.rs`, `ppo_env.rs:102, 582`, `macro_search.rs:2364`, `ppo_bindings.rs:468`, `search_bindings.rs`)**:
   - Add **`pub first_upg_taken: u8`** (`255` = none, `0..4` = first `ActionKind` bit matching `ids.rs:64-70`) directly to **`AuditSeatStats`** (ZERO `GameState` touch; populated right alongside `first_upg_turn` in `UnifiedSlot::update_rhythm` [`macro_search.rs:2364`], `HeadToHeadRunner`, and `PpoSlot::step_one` whenever `first_upg_taken == 255 && pl.upgraded != 0` via `pl.upgraded.trailing_zeros() as u8`, and exposed in BOTH `ppo_bindings.rs` and `search_bindings.rs`!). Because Ark Nova never upgrades 2 action cards in a single atomic `step_trusted`, `upgraded` transitions `0 -> (1 << a)` uniquely — giving ONE unified field powering training (`train_ppo.py`) AND Dev/Holdout evaluation (`eval_ladder.py` / `run_macro_bench.py`)!
   - Add `seat_forbid_mask: [u8; 2]` & `seat_first_upg: [u8; 2]` (4 bytes) to `PpoAuditGame` → lets `train_ppo.py` stratify audit metrics strictly into **`FREE`-only seats** vs each curriculum slice!
   - Together these power **all 4 diagnostic metrics** identically across training & eval: (i) all 5 Drop-1 subset rates (`upgrades_mask`), (ii) all 5 1st-upgrade order rates (`first_upg_taken`), (iii) `(Bu+Sp)` co-occurrence rate (`(upgrades_mask & 0x12) == 0x12`), and (iv) `<=3`-upgrade fast-finish rate (`upgrades_mask.count_ones() <= 3`)!

### 1.3 Mathematical Ark Nova Rules Safety Proof (All 5 Drop-1 + All 5 First-Upgrade Masks)

Verified directly against `crates/arknova-core/src/engine.rs:988-996, 1342-1358, 1589-1614`:
```rust
Frame::Upgrade { player } => upgrade_options(state, *player),
Frame::UpgradeOrWorker { player } => {
    let mut opts = upgrade_options(state, *player);
    if state.players[*player as usize].workers < T::MAX_WORKERS {
        opts.retain(|o| !matches!(o, ActionKey::Skip));
        opts.push(ActionKey::Worker);
    }
    opts
}
fn upgrade_options(state: &GameState, p: u8) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    if player.upgrade_count() >= 4 { return vec![ActionKey::Skip]; }
    let opts: Vec<ActionKey> = ActionKind::ALL.iter().copied()
        .filter(|&a| !player.is_upgraded(a)).map(ActionKey::Upgrade).collect();
    if opts.is_empty() { vec![ActionKey::Skip] } else { opts }
}
```
1. **Drop-1 (`forbid = 1 << a`, any `a ∈ {0..4}`) — Guaranteed `>= 1` Unmasked Legal Upgrade**:
   - Whenever ANY `ActionKey::Upgrade(*)` is legal, `player.upgrade_count() <= 3` (`engine.rs:1344`), so `5 - upgrade_count() >= 2` un-upgraded action cards exist.
   - Masking any single bit `a` ALWAYS leaves `>= 1` legal `ActionKey::Upgrade(b != a)` in `Frame::Upgrade` (and `>= 1` upgrade + optional `ActionKey::Worker` in `Frame::UpgradeOrWorker`; `Worker` is **NEVER** masked on `Drop-1` or `FREE`!).
   - When `upgrade_count == 4`, `upgrade_options` returns `[ActionKey::Skip]` (or `UpgradeOrWorker` returns `[ActionKey::Worker]`), neither of which has `w0 == WORD_UPGRADE_ID`, so the mask is a strict no-op!
   - When a game ends with `< 4` upgrades (fast finish, e.g., 2–3 upgrades), the game terminates cleanly under standard Ark Nova rules with zero mask interaction.
2. **Exact `upgrade_count == 0` Detection Bijection (Zero Brittle Scalar Offset!)**:
   - Notice in `upgrade_options(state, p)` above:
     - `upgrade_count == 0` $\iff$ all 5 `ActionKind::ALL` pass `!is_upgraded(a)` $\iff$ **`count_options(w0 == WORD_UPGRADE_ID) == 5`** (identically in BOTH `Frame::Upgrade` and `Frame::UpgradeOrWorker`!).
     - `upgrade_count >= 1` $\implies$ `count_options(w0 == WORD_UPGRADE_ID) <= 4`!
   - Therefore, Python `_score_options_common` detects `upg_cnt == 0` **branchlessly on GPU** from `option_words` alone (`n_upg_per_row == 5`), with **0 extra tensors, 100% `v17`/`v18` invariance, and zero risk of scalar-index drift**!
3. **`First-Upg(a)` (`first_upg = 1 << a`) & `UpgradeOrWorker` `Worker` Interaction (`first_upg_mask_worker = True`, Locked Cross-Spec with `TRACK4_M4_FREE5_SPEC.md §1.2`)**:
   - Active ONLY on rows where `n_upg_per_row == 5` (`upg_cnt == 0`) AND `row_first_upg_mask[row].any()` (`is_first_upg_row`).
   - **Locked Rule (`first_upg_mask_worker = True`)**: Mask **`{ActionKey::Upgrade(b != a)} ∪ {ActionKey::Worker}`** strictly on `is_first_upg_row` (**NEVER** on `Drop-1` or `FREE`!).
     - **Why**: Leaving `ActionKey::Worker` unmasked at `upg_cnt == 0` permits cold-logit `Worker` evasion (`-4.49 VP` per `#142`) on rare 1st upgrades (`Sponsors`/`Cards`/`Association`) at Step 0 before logits warm up.
     - **Non-Emptiness & Zero Spurious Policy Gradient**: Because `n_upg_per_row == 5` guarantees `ActionKey::Upgrade(a)` is strictly present in BOTH `Frame::Upgrade` and `Frame::UpgradeOrWorker`, masking `{Upgrade(b != a)} ∪ {Worker}` ALWAYS leaves **exact `n_unmasked == 1`** (`ActionKey::Upgrade(a)`), giving `logp[a] == 0.0`, `ratio == 1.0`, `entropy == 0.0`, `z_raw == 0.0` (guarded by `(v_cnt_raw >= 2.0).float()`), and **`∂logp/∂θ == 0.0` identically** — zero evasion AND zero spurious policy reinforcement, while the entire downstream episode learns fluent play after `a`-first!
   - **Mandatory Branchless GPU Safety Guard** (inherited from verified `U3a`, `model_ppo.py:1818-1821`): `forbid_mask = forbid_mask & (n_unmasked.index_select(0, owner) > 0)` guarantees **no decision row can EVER have 0 legal options**, even under synthetic corrupted inputs!

---

## 2. `MacroSearch` Force-Expand-All-5 Upgrades (`force_expand_all_upgrades: bool`)

### 2.1 Exact Code Specification (`macro_search.rs`, `search_bindings.rs`, `run_macro_bench.py`)

Add two backward-compatible opt-in fields to `MacroConfig` (`macro_search.rs:38-188`):
```rust
/// Track #4 (`M4-Free5`, default OFF = false): on `Frame::Upgrade` and `Frame::UpgradeOrWorker`,
/// bypass `skip_p1_thresh`, `min_cand_prob`, `max_cands`, and Stage-1 sequential halving so ALL
/// legal upgrade choices (plus `ActionKey::Worker` if legal, max 6 options) are evaluated via
/// Paired-CRN `16-ply` rollouts!
pub force_expand_all_upgrades: bool,
/// Optional `prior_weight` override on forced upgrade frames (`< 0.0` [default `-1.0`] = use
/// `self.cfg.prior_weight` with `prior_logp.max(-3.5)` floor so fossilized `p=1e-5` priors cannot
/// impose a `-2.5 VP` penalty; `0.0` = strictly prior-free Q ranking for Upgrade-Only ExIt!).
pub upgrade_prior_weight: f32,
```
**Why `upgrade_prior_weight` / `logp` Floor Is Critical (Caught in Forensic Audit of `macro_search.rs:2225-2229`)**:
- Look at `cand_score_at(pos)` (`macro_search.rs:2225`): `q + self.cfg.prior_weight * self.macro_cands[pos].prior_logp`.
- With `prior_weight = 0.01`, an under-explored upgrade with `p = 1e-5` (`logp = -11.51`) suffers `-0.115` (`~ -2.5 VP`!) artificial penalty in both `cand_score_at` AND `paired_crn_t` (`macro_search.rs:1663`)!
- Flooring `prior_logp` at `-3.5` (max `-0.035` tie-break) on `is_force_upgrade_root()` — or setting `upgrade_prior_weight = 0.0` during ExIt collection — eliminates artificial suppression of low-prior upgrades while keeping bit-exact default behavior (`force_expand_all_upgrades = false`).

**Exact Control-Flow Hooks in `macro_search.rs`**:
1. **Helper (`macro_search.rs:~883`)**:
   ```rust
   #[inline]
   fn is_force_upgrade_root(&self) -> bool {
       self.cfg.force_expand_all_upgrades
           && matches!(
               self.true_state.stack.last(),
               Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
           )
   }
   ```
2. **Root Gating & Full Option Expansion (`macro_search.rs:905-1005`)**:
   - `let is_force_upg = self.is_force_upgrade_root();`
   - `frame_ok = is_open || is_uow_probe || is_force_upg || ...`
   - Skip check (`line 922`): `if n_opts <= 1 || (!is_uow_probe && !is_force_upg && (!frame_ok || p1 >= skip_thresh)) { self.finish_greedy(); return; }` (note: `n_opts <= 1` at `upg_cnt == 4` still exits immediately!).
   - Candidate list (`lines 933-971`): when `is_force_upg`, set `cands = (0..n_opts).collect()` sorted descending by `root_probs` (deterministic index tie-break), **ignoring `min_cand_prob` and lifting `max_cands` to `n_opts` (`<= 6`)** so even fast presets with `max_cands = 4` (`MacroPro` / `Light-Titan`) never drop a 5th upgrade or `Worker`!
   - Notice `is_turn == false` on `Frame::Upgrade` / `UpgradeOrWorker`, so `expand_turn_macros` (`line 1049`) is NEVER triggered (clean 1-to-1 `macro_cands.len() == n_opts <= 6`).
3. **Stage-1 Sequential Halving Bypass (`macro_search.rs:1818`)**:
   - On `Gen4_Titan`, `halving_first_worlds == 0` already keeps all `n_opts` through Stage 0 (`K = 24`).
   - If `halving_first_worlds > 0` (fast presets), bypass Stage-1 halving when `is_force_upgrade_root()` (`spawn_world_batch(rem_k, &all_cands, ...)`), ensuring all `<= 6` options get equal `K` worlds for fair Finals selection & unbiased ExIt Q-vectors.
4. **Stage-2 / Stage-3 Finals & `T1-3` Top-Two Racing (`macro_search.rs:1882-2088`)**:
   - Works out-of-the-box with zero structural changes! Every legal upgrade gets Stage 0 `K = 24` Paired-CRN `16-ply` rollouts; any upgrades statistically within `t < 2.2` (`verify_top_k = 3`, or `T1-3` dynamic racing `race_t_stop = 2.4`) advance automatically to `K = 64 -> 128` tiebreakers!
   - **Diagnostic Telemetry**: Expose `upgrade_switch_counts: [u32; 5]` (how often `force_expand_all_upgrades` overrode Greedy to each `ActionKind`) in `MacroTelemetry` so Dev eval logs immediately show real-time upgrade switching rates!

### 2.2 Exact `NN/dec` & Wall-Clock Cost Calculation (Anchored to Live A100 `g2d_summary.json`)

From live A100 `g2d_summary.json` (`100` games, `M4 3B`, `Gen4_Titan` `K=24→64→128, H=16, opp=2, me=2`, `cuda_graph_policy=True`, `threads=6`):
- **Baseline per seat-game**: `177.39` decisions/g, `75.35` searched decisions/g (`42.5%`), **`1,650,680` NN/g (`9,305.4` NN/dec)**, **`21,904` NN/searched decision**, `avg_rollout_steps = 80.5`, `46.22 s/g` (2 search seats → `23.11 s/seat-game`; `50.6%` Rust / `49.4%` GPU).
- **Measured Upgrade-Frame Counts (100 games, Seat A)**:
  - `Frame::Upgrade`: `301` total (`3.01`/g), only `42` searched (`14.0%`, `86.0%` skipped by `skip_p1_thresh=0.975`), `8` overridden.
  - `Frame::UpgradeOrWorker`: `101` total (`1.01`/g), only `27` searched (`26.7%`), `5` overridden.
  - **Total**: **`4.02` upgrade decisions/seat-game**, of which `0.69`/g are currently searched → **`+3.33` newly forced upgrade searches/seat-game**.
- **Exact Legal Option Count `C`**:
  - Upgrade #1 (`5` upgs) + #2 (`4`) + #3 (`3`) + #4 (`2`) → mean `3.50` upgrades + `0.25` `Worker` (`1.01/4.02` UoW frames) = **`C_avg = 3.75` options/frame** (strict max `6`, ZERO `expand_turn_macros` multiplier!).
- **Exact Added Rollout & NN Cost on `Gen4_Titan`**:
  - Per newly forced upgrade decision (`C = 3.75`, non-Turn 2-ply/3-ply effective fork factor `~1.35×`):
    - Stage 0 (`K=24`): `24 × 3.75 × 1.35 = 121.5` branches.
    - Stage 2 (`verify_extra=40`, `~65%` close rate, `~2.4` finalists): `0.65 × 40 × 2.4 × 1.35 = 84.2` branches.
    - Stage 3 (`verify_stage3=64`, `~20%` tiebreaker rate, `2` finalists): `0.20 × 64 × 2 × 1.35 = 34.6` branches.
    - **Subtotal**: `~240.3` branches × `80.5` policy steps + `~390` value evals ≈ **`~19,730–21,000` NN/decision** (virtually identical to baseline `21,904` NN/search!).
  - **Total Game-Level Delta**:
    - Newly forced (`3.33`/g × `21,000`): **`+69,930` NN/g** (`+394` NN/dec).
    - Bypassing `min_cand_prob` on the `0.69`/g already searched (`+1.55` extra cands × `24 × 1.35 × 80.5`): **`+2,780` NN/g** (`+16` NN/dec).
    - **Expected Total Overhead**: **`+72,710 / 1,650,680 = +4.40%` NN/dec** (`9,305 → 9,715 NN/dec`).
    - **Worst-Case Upper Bound** (if `M4-Free5` triggers Stage 2 + 3 on **100%** of all 4 upgrade choices due to near-tied 5-way EVs): **`+6.07%` NN/dec** (`9,305 → 9,870 NN/dec`).
    - **Wall-Clock Impact**: Both Rust (`50.6%`) and CUDA-Graph GPU (`49.4%`) scale linearly at high `avg_bs >= 1,200` → **`+4.4% to +6.1%` wall-clock** (`46.22 → 48.3–49.0 s/g` for 2-seat mirror), **strictly inside `< +5–8%`!**
    - **Combined with `T1-3` Top-Two Racing (`top_two_racing=true`)**: Clear upgrade winners exit after `K=24` (`t >= 2.4`) without a fixed `40+64` block, dropping net overhead further to **`+3.2%–4.5%`**!

### 2.3 Critical Analysis: `M4-Free5` vs Fossilized `M4 3B` (Why Sprint 4A Predicts the Exact Divergence!)

| Model Evaluated with `force_expand_all_upgrades=True` | Expected Search Behavior on `Frame::Upgrade` / `UpgradeOrWorker` | Why? |
|---|---|---|
| **Fossilized `M4 3B` (`0.0%` `Sponsors II`, `0.0%` `Ca`-drop)** | **Confirms Sprint 4A!** Near-`0%` `Sponsors II` adoption (`< 2%`); ONLY modest `1st-upgrade` reordering among already-fluent `{Bu, An, Ca, As}` (`g2d` already saw `19%` override on unskipped `Upgrade` frames!). | Inside each `16-ply` rollout after forcing `Sponsors II`, `M4 3B`'s rollout policy does NOT know how to play `Sponsors II` / `Build I` economy AND `M4 3B`'s `V_world` has **0.0% training support** on `upgraded[Sp] == 1` (Sprint 4A measured true forced return `-0.858` vs `V_world = -0.598`!). **Do NOT use `M4 3B + force_expand_all_upgrades` as a viability test for `Sponsors II` or `(Bu+Sp)`!** |
| **`M4-Free5` (Post Phase-1 5-Drop-1 + 5-First-Upg Curriculum → Phase-2 `100% FREE`)** | **Unlocks True Real-Time 5-Choose-≤4 Switching!** Search dynamically switches BOTH subset (all 5 Drop-1 combos incl. **`Bu+Sp`**, plus `<=3`-upgrade fast finishes) AND 1st-upgrade order (`An/Bu/Ca/As/Sp`) in real time based on Turn 5–20 hand/display/project state! | Every one of the 5 upgraded card states, all 5 Drop-1 subsets (incl. `Bu+Sp`), and all 5 1st-upgrade openings are **in-distribution** for BOTH `M4-Free5`'s `16-ply` rollout policy AND `M4-Free5`'s `V_world`! Search compares genuine fluent downstream continuations rather than crippled out-of-distribution rollouts. |

**Recommended Role on `M4 3B`**: Run `force_expand_all_upgrades=True` on `M4 3B` ONLY as a cheap **1-time `20`-deal (`40g`, `~15 min` A100) control/overhead verification** confirming `+4–6%` latency and near-zero `Sponsors II` adoption on fossilized weights — never as a Go/No-Go gate for `M4-Free5`!

---

## 3. Upgrade-Frame-Only Unbiased ExIt Distillation (`distill_upgrade_exit.py`)

### 3.1 Absorbing Every Sprint 4B Lesson (Why All-Frame ExIt Failed vs Why Upgrade-Only Works)

Sprint 4B (`SEARCH_AND_JOINT_PIPELINE_HANDOFF_V3.md §3.3–3.4`) falsified two fatal ExIt anti-patterns that we **strictly ban**:
1. **BANNED — All-Frame Distillation**: On 800 games (`120,594` rows), distilling `act_build`, `discard_hand`, `take_card`, and `cons_tile` caused net **negative transfer**, eroding spatial/card intuition built over 15M PPO games.
   - **Our Fix**: Distill **STRICTLY ONLY `Frame::Upgrade` and `Frame::UpgradeOrWorker`** (`n_opts ∈ [2, 6]`), while anchoring ALL non-upgrade frames via explicit `MMD k3 / KL` regularization (`KL_non_upgrade <= 0.003`, `act_build` top-1 agreement `>= 99.0%`) and **100% frozen value trunks (`max_value_weight_diff == 0.0`)**!
2. **BANNED — Override Upsampling (`4×–8×`)**: Sprint 4B Batch 1–2 proved `4×–8×` weighting of search overrides breaks Bayes base rates (`val_ent 0.53 → 0.83`, confirmation retention `99.8% → 91.4%`, held-out `val_dq_gain = -0.00032`).
   - **Our Fix**: **STRICTLY `w = 1.0` UNBIASED sampling** across 100% of Upgrade frames (confirmations AND overrides identically weighted!), using unbiased **`Direct-EV`** or **`Q-Softmax KL`**, and tracking held-out unseen-deal **`val_dq_gain` AND `val_cf >= 96.0%`**!
3. **Why Upgrade Frames Are High-Learnability (Unlike `Frame::Turn`'s `7.7%` Saturation)**:
   - `Frame::Upgrade` / `UpgradeOrWorker` has **tiny action space (`<= 6` discrete options)**, occurs only `~3.5–4.0` times/game, and its optimal choice depends heavily on **long-horizon macro state ALREADY encoded cleanly in `v18`** (map ID, hand cards, played animals/sponsors, open conservation projects, `upgraded[5]` bits, action-slot positions, break/VP progress) — NOT 16-ply exact draw-order luck!
   - **Prerequisite**: Run ONLY after `M4-Free5` completes Phase 2 (`100% FREE`) and confirms fluent downstream play across all 5 upgrades (never on fossilized `M4 3B`!).

### 3.2 High-Speed Upgrade-Only Search Collector (`~15×` Faster Than Full `Gen4_Titan`!)

To collect `12,000–16,000` unbiased Upgrade Q-vectors in **`40–60 min` on A100** (instead of `12+ hours` of full `Gen4_Titan`):
- Add **`frame_scope = 4` (`UpgradeOnly`)** to `macro_search.rs`:
  - **CRITICAL Short-Circuit Guard (`macro_search.rs:906-910`)**: In existing `apply_root_policy`, `is_open` (`ActionDraft`/`SetupKeep`) and `is_eg` (`is_endgame`) short-circuit `frame_ok = true` BEFORE checking `should_consider_frame(f, frame_scope)`! Therefore, when `self.cfg.frame_scope == 4`, `frame_ok` MUST be gated strictly as:
    `let frame_ok = if self.cfg.frame_scope == 4 { matches!(frame, Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })) } else { is_open || is_uow_probe || is_force_upg || (!is_trivial && (is_eg || frame.is_some_and(|f| should_consider_frame(f, self.cfg.frame_scope)))) };`
    so opening & non-upgrade endgame frames are **strictly skipped** (while late endgame `Frame::Upgrade` frames still inherit `endgame_horizon_turns = 99` for exact terminal rollouts!).
  - Pair with `force_expand_all_upgrades = true`, `halving_first_worlds = 0`, `upgrade_prior_weight = 0.0`, **`num_worlds = 32` AND `endgame_worlds = 32`** (strictly equal `K=32` Paired-CRN worlds across BOTH midgame & endgame upgrade frames and ALL `n_opts <= 6` options, preventing endgame upgrade frames from silently inheriting `48` worlds!), `horizon_turns = 16`, `endgame_horizon_turns = 99`, `traj_val_turn = 8, traj_val_weight = 0.45`, `terminal_anchor_mode = 1`, `use_public_info_v2 = true`, `opp_reply_cands = 2, me_next_cands = 2`, `verify_extra_worlds = 0` so every option has identical `K=32` worlds with zero selection bias!
  - **Rust Collector Pattern**: Follow Track #3's verified `PostLeafCollectorRunner::drain_encoded_pairs` pattern (`post_leaf.rs:1010`), encoding captured upgrade records + uniform non-upgrade anchor records with `EncodeConfig { privileged: false, v18_housing, .. }` directly into `.npz` shards.
  - **On all `~173` non-upgrade decisions/seat/game**: execute **0-sim Greedy `M4-Free5`** (matches exact 0-sim deployment & rollout policy distribution!), while **uniformly sampling `~15` non-upgrade states/game** (`p_anchor ≈ 0.085`) into a companion anchor buffer (`state + options + frozen logp_0`, **0 extra search cost!**).
  - **On every `Frame::Upgrade` / `UpgradeOrWorker` (`n_opts >= 2`)**: run `K=32` Paired-CRN `16-ply` search across ALL legal options, log the unbiased Q-vector, and **play the search-chosen move `a* = argmax Q_search`** (true Expert Iteration so Upgrade #2/#3/#4 states lie on the expert trajectory!).
- **Measured Throughput Calculation (`g2d_summary.json` anchored)**:
  - Each `K=32` upgrade search (no Stage 2/3, `C_avg = 3.75`, `1.35×` fork factor) runs `32 × 3.75 × 1.35 = 162` branches (`~13,200` NN evals, `~0.19 s` on A100 with CUDA Graph ON & `parallel_games = 128`).
  - At `~8.0` upgrade decisions per 2-seat mirror game: **`~1.5–2.0 s/game`** (`1,500–2,000` mirror games across all 10 maps = **`12,000–16,000` unbiased Upgrade Q-vectors + `25,000` uniform non-upgrade anchor states in `40–60 min` A100!**).
  - **Disjoint Seeds**: Strictly `seed_base >= 20350000` (zero overlap with Dev `20261300`, Holdouts `20261209/20261219/20262000`, or Track #3 `20310000`).

### 3.3 Exact Shard Schema (`upgrade_exit_shard_*.npz` & `anchor_shard_*.npz`)

All tensors stored strictly **de-privileged (`privileged = false`)** — **0-bit Zero-Leak** on policy training inputs:
- **Upgrade Shard (`[N, ...]`)**:
  - Packed `v18` state & ragged option arrays (`scalars, context, packed_card_ids, packed_set_extras, packed_slot_kind, maps_dyn, maps_bid, option_words, option_cards, option_numbers, option_cell_ids, option_packed_slots, option_build_cat, counts, owner`).
  - Metadata: `deal_seed[N]`, `game_id[N]`, `seat[N]`, `turn_number[N]`, `frame_kind[N]` (`0=Upgrade, 1=UpgradeOrWorker`), `upgrade_count[N]` (`0..3`), `n_opts[N]` (`2..6`).
  - Unbiased Search Targets (`[N, 6]`, zero-padded past `n_opts`):
    - `pi_0[N, 6]`: pre-search frozen `M4-Free5` probabilities.
    - `q_mean[N, 6]`: **raw unbiased** `cand_sums[c] / cand_cnts[c]` (**ZERO `prior_weight * logp` contamination!**).
    - `q_se_vs_best[N, 6]`: exact Paired-CRN SE of `Q(a*) - Q(a)` across the `K=32` shared worlds.
    - `k_worlds[N]`: exact shared world count (`32`).
    - `chosen_idx[N]`, `greedy_idx[N]`.
- **Non-Upgrade Anchor Shard (`[M, ...]`)**:
  - Identical packed `v18` state + ragged option arrays across uniform non-upgrade frames (`act_build`, `turn`, `act_animals`, `act_sponsors`, `act_cards`, `act_association`, `discard_hand`, `take_card`, `setup_keep`, `action_draft`), plus frozen `M4-Free5` `logp_0` per option!

### 3.4 Exact Unbiased Distillation Objective & Anti-Drift Guards (`distill_upgrade_exit.py`)

Split strictly by **`deal_seed` (80/20 unseen-deal train/val, ZERO shared deals or games; fixed-epoch evaluation, ZERO epoch-max selection bias!)**:

1. **Unbiased Upgrade-Frame Policy Loss (`w = 1.0`, zero override upsampling)** — race both targets on unseen-deal val:
   - **Arm U1 — Unbiased `Direct-EV` (`w = 1.0`)**:
     $$\mathcal{L}_{\text{EV}}(\theta) = -\frac{1}{|B_{\text{upg}}|} \sum_{s \in B_{\text{upg}}} \sum_{a=1}^{n_s} \pi_\theta(a \mid s)\,\Big(Q_{\text{search}}(s, a) - \bar{Q}_{\pi_0}(s)\Big) + \beta_{\text{kl}}\,D_{\text{KL}}\!\big(\pi_0(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big)$$
     where $\bar{Q}_{\pi_0}(s) = \sum_a \pi_0(a|s)\,Q_{\text{search}}(s, a)$ centers rewards to zero expected baseline (`-L_EV == ΔEV_gain` directly!), Forward KL outperforms Reverse KL on rare options ($\pi_0 = 0.01$), and **$\beta_{\text{kl}} \in \{0.01, 0.02\}$** prevents overfitting `|ΔQ| < SE` ties without blocking genuine `+0.05` (`~+1.0 VP`) argmax flips at $\pi_0 = [0.90, 0.10]$ (which $\beta_{\text{kl}} = 0.05$ would suppress!).
   - **Arm U2 — Unbiased `Q-Softmax KL` (`w = 1.0`)**:
     $$p^*_\tau(a \mid s) = \text{softmax}_a\!\left(\frac{Q_{\text{search}}(s, a)}{\tau}\right),\quad \tau \in \{0.04, 0.06\},\quad \mathcal{L}_{\text{QKL}}(\theta) = \frac{1}{|B_{\text{upg}}|}\sum_{s \in B_{\text{upg}}} D_{\text{KL}}\!\big(p^*_\tau(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big)$$
2. **Mandatory Non-Upgrade `MMD k3` / Forward-KL Anchor (`L_anchor`)** on every minibatch (`50%` upgrade + `50%` anchor rows):
   $$\mathcal{L}_{\text{anchor}}(\theta) = \frac{1}{|B_{\text{anc}}|} \sum_{s \in B_{\text{anc}}} D_{\text{KL}}\!\big(\pi_0(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big), \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{upg}} + \lambda_{\text{anc}}\,\mathcal{L}_{\text{anchor}}$$
   with $\lambda_{\text{anc}} \in \{2.0, 5.0\}$ (or symmetric `MMD k3` `exp(Δ) - 1 - Δ` matching `T1-5`).
3. **Strict Parameter-Scope Isolation (`max_value_weight_diff == 0.0`)**:
   - **100% Frozen**: `value_trunk`, `val_head`, `mgn_head`, `obs_value_trunk`, `obs_val_head`, `obs_mgn_head`, `aux_inc_*`, `action_cat`, `build_cat` (guarantees **zero `Vsharp28k` saturation drift** AND **zero `act_build` / `turn` category-head drift!**).
   - **Race 2 Policy Scopes**:
     - `Scope A (Pol-Head Only)`: train ONLY `policy_trunk`, `pol_state_proj`, `pol_opt_proj`, `pol_state_gate`, `pol_opt_gate`, `pol_tail` (`lr = 1e-4`, `wd = 1e-2`, `epochs = 10` fixed).
     - `Scope B (Pol-Head + 0.2× Encoder)`: also unfreeze shared encoder at `0.2× LR` (`2e-5`) under $\lambda_{\text{anc}} = 5.0$ (only promoted if strictly beating Scope A on unseen-deal `val_dq_gain` while meeting all non-upgrade drift guards!).
4. **Optional Post-ExIt PPO Polish (`50M–100M` `100% FREE` PPO, `~40 min` A100)**:
   - Only if offline & 0-sim Dev gates PASS and upgrade distribution shifts by `>= 5%`: run brief `50M` pure `100% FREE` PPO (`lr = 2e-5`, zero masking) so `V_world`/`V_obs` and non-upgrade turns re-equilibrate cleanly with the improved upgrade policy!

---

## 4. Verification Matrix, Unit Tests & Falsifiable Go/No-Go Gates

### 4.1 Mandatory Unit Tests (MUST PASS 100% Before Any A100 Training/Collection)

| Gate | Scope | Exact Assertion |
|---|---|---|
| **`U-F5-1`** | `ppo_env.rs` + `eval_match.rs` + `ppo_bindings.rs` + `search_bindings.rs` (`cargo test` + `clippy -D warnings`) | (1) Default `emit_curriculum_meta=false`: **0.0 diff** vs legacy `PpoVecEnv`, `90/90` Oracle parity `0.0`; (2) `emit_curriculum_meta=true`: exact empirical frequencies match `(p_drop1, p_first_upg, p_free)` within `3σ` over 10k resets; (3) `VsOpponent` opp seat ALWAYS `(0, 0)`; (4) `BufferTooSmall` retry returns identical saved curriculum arrays without double-stepping; (5) `BootstrapMeta` matches `StepMeta.next` slot-for-slot across resets; (6) `set_upgrade_curriculum(..., immediate=false)` preserves active episodes and applies cleanly on next reset; (7) unified `AuditSeatStats.first_upg_taken` matches exact first upgraded bit on 100% of completed games across `PpoVecEnv`, `HeadToHeadRunner`, and `MacroH2HRunner`. |
| **`U-F5-2`** | `model_ppo.py` Dual-Side Row Mask (`bf16` + `fp32`) | Across 2,000 real `Frame::Upgrade` + `UpgradeOrWorker` batches covering ALL 5 Drop-1 masks + ALL 5 First-Upg masks + `FREE`: `0` forbidden picks (`P == 0.0`), `n_unmasked >= 1` on 100% of rows, `upg_cnt == 0 <==> n_upg_opts == 5` verified 100%, `first_upg_mask_worker=True` enforces exact `n_unmasked == 1` (`Upgrade(a)`) on BOTH `Frame::Upgrade` & `UpgradeOrWorker` at `upg_cnt == 0` while NEVER masking `Worker` on `Drop-1` or `FREE`, `ratio ∈ [1-1e-6, 1+1e-6]` at update 0, all grads finite, exact `0.0` grad on 1-option forced rows. |
| **`U-F5-3`** | `macro_search.rs` `force_expand_all_upgrades` (`cargo test` + Zero-Leak) | (1) `force_expand_all_upgrades=false` bit-exact to `v4.2/v4.3`; (2) `force_expand_all_upgrades=true` expands all `2..=6` options even when `p1 = 0.9999` and `max_cands = 4`, skips cleanly when `n_opts == 1` (`upg_cnt == 4`); (3) 6-zone×4-phase Zero-Leak test PASS; (4) `upgrade_prior_weight = 0.0` yields `cand_score == raw_q_mean` (`diff == 0.0`); (5) `frame_scope = 4` (`UpgradeOnly`) searches strictly `Frame::Upgrade | UpgradeOrWorker` (0 opening/non-upgrade endgame searches) with identical `num_worlds = endgame_worlds = 32`. |

### 4.2 Falsifiable Dev `20261300` Go/No-Go Gates & Compute Budget (Zero Holdout Peeking!)

| Stage | Prerequisite | A100 Budget | Hard Falsifiable Go / No-Go Criteria (Dev `20261300`, `fail=0, trunc=0`) |
|---|---|---|---|
| **G-S1: `force_expand_all_upgrades` on `M4-Free5` (Phase 3 ExIt Trigger)** | `M4-Free5` Phase 2 PASS | `~1.3h` (`50` deals = `100g` `Gen4_Titan` vs `M4-Free5` standard `Gen4_Titan`) | **GO (Search Plugin + Trigger Phase 3 ExIt)** harmonized with `TRACK4_M4_FREE5_SPEC.md`: overhead `<= +8%` wall-clock AND **`paired_vp >= +1.0 VP` on 50 deals (`100g`)** (or `>= +0.8 VP` on 100 deals `200g`); **NO-GO** if `paired_vp <= -0.5 VP`. |
| **G-E1: Upgrade-Only ExIt Offline Gate** | `M4-Free5` Phase 2 PASS | `~50 min` (`1,500–2,000` mirror games `K=32` Upgrade-Only collector + `~3 min` distill) | **GO to H2H** ONLY if unseen-deal `val_dq_gain >= +0.005` (`p < 0.005`), `val_cf >= 96.0%`, `KL_non_upgrade <= 0.003`, `act_build` top-1 agreement `>= 99.0%`, `max_value_weight_diff == 0.0`. |
| **G-E2: Upgrade-Only ExIt Online Gate** | `G-E1` PASS | `~4 min` 0-sim (`100` deals = `200g`) + `~1.3h` search parity (`50` deals = `100g`) | **PROMOTE** if 0-sim Greedy `M4-Free5-ExIt` beats pre-ExIt `M4-Free5` by **`>= +1.0 VP` (`WR >= 52.5%`)** AND `MacroSearch` parity `>= -0.5 VP` (zero search degradation!). Only then unlock ONE-SHOT Holdout (`20261209` / `20262000`). |
