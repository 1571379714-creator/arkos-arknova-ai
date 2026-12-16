# Track #3 Design Specification: `Vrank-M4`
## Frozen-Policy Post-Leaf Terminal CRN Sibling-Ranking + Recurring-Income & Development-Potential Auxiliary Value Head

- **Owner**: `engine-search-audit`
- **Target Base Model**: `M4 3B` (`/ema_3000M.pt`, `10.9M`, 10-map `v18_housing`, `card=128, opt=160, pol=224, state_dim=256, trunk=640x3, SetFiLM(12q,4h), HexGNN(2L,48d,3hop), value_head="mse", vp_skip=None`)
- **Search Base**: Track #1 `MacroSearch v4.2` (`use_public_info_v2=True`, `use_packed_obs=True`, `terminal_anchor_mode` chosen from `G2b/G2c` Dev `20261300` winner)
- **Measured A100 Grounding** (from Track #1 `#49–#51` & Track #2 `#38` on shared A100 `opt-pipeline`, `threads=6`, `plan6a` co-resident):
  - `M4 3B` 10-map `v4.1 Gen4_Titan` vs `Greedy` (60g Dev `20261300`): **90.0% WR**, **`+25.02 ± 1.92 VP`**, `31.15 s/g` (`173.2 ms/dec`), `avg_vp=20.32`, `avg_turns=30.85`, **`verified_a=2,793/4,582` (`61.0%` of searches reach close Stage 2/3 decisions)**, **`term_leaves=31.6%`** (`68.4%` non-terminal leaves decided directly by `V_leaf`), `a_pol_states=95.7M` vs `a_val_states=1.76M` (`ValueOnly` is only **1.8%** of all NN forwards!).
  - Track #1 Packed `v4.2` (`G2a`): **`22.91 s/g`** (`0.736×`, `125.2 ms/dec`, `0.723×`), `peak_vram=1.125 GiB`; Dual-search `G2b` (100g `v4.2 m1` vs `v4.1`): **`46.78 s/g`**, **`+2.46 ± 1.61 VP` (`t=+1.531`)**, `fail=0, trunc=0`.
  - Track #2 `fit_vobs.py` (`val_horizon=420`, 10 maps): `ALL ECE=1.73%`, `Brier=0.1744`, `frozen_drift=0.0`, `v_obs_priv_leak=0.0`.

---

## 0. Problem Statement & Anti-Dead-End Thesis

Why `M4 3B` + `MacroSearch v4.2` STILL leaves substantial ELO on the table, and why Sprint 4B `Vsharp28k` failed to capture it:

1. **The Decision Bottleneck (`68.4%` Non-Terminal Leaves × `61.0%` Close Finals)**:
   - In `Gen4_Titan` on `M4 3B`, **61.0%** of all searched decisions (`46.6` decisions/game per seat!) trigger Stage 2/3 CRN Finals Verification because top-2 distinct-root moves `(a_best, a_runner)` have indistinguishable `Q` estimates within `t < 2.2`, and **68.4%** of all rollout leaves terminate at the `t + 16` `Frame::Turn` horizon rather than `state.over == true`.
   - At `t + 16`, two sibling moves `(a_best, a_runner)` have nearly identical immediate VP (`|ΔVP| ≈ 0–4`), differing mainly in **midgame economic engine quality** (next-break income, kiosk/sponsor synergy, remaining breaks before end-trigger) and **development potential** (empty enclosure capacity, upgrade timing, project reachability, hand-to-board conversion).
2. **Why Standard PPO Critic & Sprint 4B `Vsharp28k` Failed**:
   - Standard single-state MSE `E[(V(s) - z)^2]` spends ~95% of gradient norm fitting noisy game-to-game luck (`±1` from future draws), NOT the tiny `ΔV ≈ 0.02–0.12` ranking gap between two CRN-paired sibling leaves from the same root.
   - Sprint 4B `Vsharp28k` retrained the critic without a base anchor on single-state returns, blowing up tail saturation `P(|V| >= 0.8)` (`V ≈ ±0.95` on both siblings → `ΔV ≈ 0`, destroying CRN tiebreaking precision and losing `-4% WR` in Holdout search!).
   - Meanwhile, `v5.1` hand-crafted heuristics hit a hard ceiling (`-0.25 VP` in search) because fixed linear weights over-value income after the final break and cannot capture map/card synergies.
3. **`Vrank-M4` Core Thesis**:
   - Freeze `M4 3B`'s policy and backbone **100% (`max_policy_weight_diff == 0.0`)**.
   - Collect **on-distribution Paired-CRN sibling snapshots** at **BOTH `t + 8` (45% `Gen4_Titan` TD anchor) AND `t + H` (55% leaf horizon)** from close Stage 2/3 decisions in `MacroSearch v4.2`, then continue **both leaves to exact `state.over == true`** using the frozen `M4 3B` policy (zero circularity, zero value bootstrapping!).
   - Train a compact **`0.7M–1.4M` zero-init bounded residual value refiner** directly on the **exact search leaf objective `v_leaf = (1 - w_m)*vw + w_m*tanh(vm/20)`** using:
     1. **Unbiased Pairwise CRN Difference Regression (`L_diff`, zero Jensen bias)** raced head-to-head against **Scale-Locked Sibling-Ranking BCE (`L_rank_bce`, `tau == tau_label`)**,
     2. **Base-Value Anchor + Saturation Guard (`L_anchor` + `L_sat`)** directly preventing `Vsharp28k` saturation (`ΔP(|V|>=0.8) <= +3.0%`),
     3. **Canonical 12-Target Realized Post-Leaf Auxiliary Heads (`L_aux`, 100% shared with Track #4)** predicting actual future break income & appeal/conservation/VP growth (strictly zeroed after the final break — zero heuristic bias!).
   - Because `ValueOnly` is only **1.8%** of all NN forwards in `Gen4_Titan`, adding a `0.7M–1.4M` residual refiner adds **`< 0.3%` search wall-clock overhead**!

---

## 1. `PostLeafCollector` Rust & Python Architecture

### 1.1 Zero-Regression Extension to Track #1 (`arknova-core` & `arknova-search`)

To keep Track #1 `MacroSearch v4.2` 100% untouched in normal play and preserve **90/90 + 10/10 Frozen Oracle parity (`max_obs_diff == 0.0`)**:

1. **Two Zero-Cost `PublicEvent` Variants in `crates/arknova-core/src/public_events.rs` + `engine.rs`**:
   - Add two variants to `PublicEvent` (emitted via existing `emit_if(state.probing_venom, || ...)` — 1 thread-local `bool` check, 0 alloc when inactive, ZERO `GameState` fields added!):
     - `BreakIncomeBegin { money: [i32; 2], appeal: [i32; 2], conservation: [i32; 2] }` — emitted in `engine.rs` `Frame::Break` at the exact `phase == 1 -> 2` transition (`engine.rs:2206`, after hand-limit discard & display refill, strictly BEFORE any seat receives break income).
     - `BreakIncomeEnd { money: [i32; 2], appeal: [i32; 2], conservation: [i32; 2] }` — emitted in `engine.rs` `Frame::Break` at `phase == 3` (`engine.rs:2251`, right AFTER both seats finish ALL break income including appeal, kiosks, flat map income, and interactive `BreakOrder` / Marine / Arcade sponsors, right before `check_end(state, true)`).
   - **Exactness Guarantee**: Captures 100% of Ark Nova break income across all 10 maps, all 80 sponsors, and Marine Worlds / Arcade break orders — whether auto-resolved inside `advance_forced` or interactively resolved across multiple `BreakOrder` choices — with **zero hand-crafted income formulas**.
   - **Automatic Post-Final-Break Zeroing**: If a continuation from `s_leaf` reaches `state.over == true` without firing `BreakIncomeBegin -> BreakIncomeEnd`, then `rem_breaks == 0`, `next_break_inc == 0`, and `rem_total_inc == 0` automatically!

2. **New Module `crates/arknova-search/src/post_leaf.rs` (Zero Mutation to `MacroSearch` Play Path)**:
   - Uses an opt-in capture flag `capture_close_pairs: bool` (default `false`) on `MacroConfig` (or a dedicated `PostLeafCollectorRunner` wrapping `MacroH2HRunner`'s exact search loop).
   - **Root Pair Selection Criterion (Close Distinct-Root Siblings)**:
     At the end of Stage 0/1/2 inside `MacroSearch::transition_phase`, right before finalizing:
     - Sort active candidates (evaluated on the full world count `max_cnt`) by `cand_score_at(i)` descending.
     - Let `best = active[0]`, `top_root = macro_cands[best].root_idx`.
     - Find highest-scoring distinct-root rival `runner = active[1..].find(|i| macro_cands[i].root_idx != top_root)`.
     - **Close-Pair Trigger**: Capture this decision iff ALL hold:
       1. `runner` exists, AND (`|cand_score_at(best) - cand_score_at(runner)| <= 0.14` OR `paired_crn_t(best, runner) < 2.5`) — exact match to the Stage 2/3 uncertainty regime where `V_leaf` actually flips moves!
       2. Frame is non-trivial (`Frame::Turn`, `ActBuild`, `ActAnimals`, `ActAssociation`, `ActSponsors`, `ActCards`, `SetupKeep`, `ActionDraft`, `FreeBuild`, `DiscardHand`, `ConservationTile`, `TakeCard`).
       3. **Anti-Autocorrelation Subsampling**: Deterministic hash/RNG subsample at `p_sample = 0.25` (yielding `~10–14` independent decisions spread evenly across opening/midgame/late-midgame per game, capped at `max_decisions_per_game = 16`, stratified across turn buckets `T <= 10`, `11–20`, `21–30`, `> 30`!).
   - **Exact Paired-CRN Leaf Extraction `(s_a^(k), s_b^(k))`**:
     - Instead of cloning all `48` worlds during search (memory bloat), when a root decision is selected for capture, record a compact **`CapturedRootDecision`**:
       - `root_state: GameState` (with sanitized `public_hand` via `PublicKnowledgeTracker`!)
       - `knowledge: PublicKnowledgeTracker` (for `root_actor`)
       - `root_actor: u8`, `root_turn: u16`, `frame_kind: &'static str`, `map_ids: [MapId; 2]`
       - `cand_a: (ActionKey, Option<ActionKey>)` (`root_opt`, optional `sub_opt` from `MacroCand`)
       - `cand_b: (ActionKey, Option<ActionKey>)`
       - `det_seed_base: u64` (fresh RNG seed derived from `(game_seed, decision_idx)` — independent of the worlds used to decide the move so there is **ZERO selection-bias leakage from world noise into the CRN labels!!**)
     - **CRITICAL ANTI-SELECTION-BIAS DETAIL (Red-Team Proof!)**:
       If you reused the *exact same* determinized worlds `w_1..w_K` that triggered `|Q(a) - Q(b)| <= 0.14`, you would condition on the worlds' random draw outcomes (Winner's Curse / selection bias). Spawning `K_pair = 4` **fresh** CRN worlds `w'_1..w'_4` via `constrained_determinize_v2(root_state, root_actor, pk, det_rng, data)` from `det_seed_base` guarantees **100% statistically unbiased Paired-CRN labels** while staying 100% on-distribution with `MacroSearch v4.2`'s determinizer!
   - **Two-Stage Batched Rollout in `PostLeafContinuationRunner` (Pure `PolicyOnly`, Packed `B = 2048`)**:
     - **Stage P1 (Root → Dual Horizons `t + 8` AND `t + H`, ZERO Extra Rollout Cost!)**:
       - **Why BOTH `t + 8` and `t + H` (`H = 14` opening / `16` midgame)**: `Gen4_Titan` (`verify_track1.py:75-76`) weights `t + 8` at **`45%`** (`traj_val_turn=8, traj_val_weight=0.45`) and `t + H` at **`55%`**. Snapshotting only `t + 16` would leave `45%` of `Gen4_Titan`'s value calls out-of-distribution!
       - In each fresh CRN world `w'_k` (`k = 0..K_pair`), apply `cand_a` to clone `st_a` and `cand_b` to clone `st_b` (with explicit `debug_assert!` verifying `MacroCand.sub_opt` legality after `root_opt` + `advance_forced` on fresh `w'_k` — valid per `macro_search.rs:704-709` deterministic subframe-lift invariant; release safety fallback increments `sub_opt_mismatch` and skips the world).
       - Roll both forward with **frozen `M4 3B` greedy policy (`temp = 0.0`, exact `Gen4_Titan` rollout policy!)** capturing:
         1. **Mid-Trajectory Snapshot (`snap_horizon = 8`)** when `total_turns >= root_turn + 8` at `Frame::Turn` (or `state.over == true`), AND
         2. **Leaf-Horizon Snapshot (`snap_horizon = H ∈ {14, 16}`)** along the **exact same rollout** when `total_turns >= root_turn + H` at `Frame::Turn` (or `state.over == true`, safety cap `max_steps = 300`).
       - **Pair Filtering (applied independently at each `snap_horizon ∈ {8, H}`)**:
         - If **BOTH** `s_a.over` and `s_b.over` are already `true` → **DROP** that snapshot (no `V_leaf` call happens on exact terminals in `v4.2 mode >= 1`!).
         - If **EXACTLY ONE** is terminal (e.g., `s_a.over == true`, `s_b.over == false`) → **KEEP** (`is_term_a = true, is_term_b = false`, calibrating `Vrank` directly against exact terminal anchors!).
         - If **BOTH** are non-terminal (`~80–85%` of kept pairs) → **KEEP** (`is_term_a = false, is_term_b = false`).
       - Immediately encode every kept snapshot pair into **packed `v18` buffers** (`privileged = True`, capturing BOTH public `inputs` and determinized `priv_*`!) and snapshot baselines `(appeal_0, cons_0, vp_0, money_0, turns_0, leaf_actor)` PLUS `(world_idx, snap_horizon)` so training applies exact `0.45 / 0.55` horizon weighting (and offline ablations can also compare full dual-snapshot vs 50/50 per-world stratified `k ∈ {0,2} → t+8, k ∈ {1,3} → t+16` with zero re-collection!).
     - **Stage P2 (Horizon `t + H` → Exact `state.over == true`, Shared Across Both Snapshots!)**:
       Continue every non-terminal leaf `s_a^(k)` and `s_b^(k)` in lockstep with **frozen `M4 3B` greedy policy (`temp = 0.0`)** inside `capture_public_events(...)` (recording every `BreakIncomeBegin`/`BreakIncomeEnd` with step/turn markers so `t + 8` and `t + H` each compute their exact own post-snapshot suffix targets!) until `state.over == true` (safety cap `1,000` steps; if either sibling truncates, drop both snapshots for that world — expected `< 0.1%`).
       - Note on **CRN Coupling**: Because `s_a^(k)` and `s_b^(k)` were spawned from the SAME determinized world `w'_k` (same `deck`, `final_deck`, `opp.hand`, `rng` seed), both trajectories face the exact same hidden information environment!
       - **Zero Circularity Proof**: Stage P2 NEVER invokes `V_world` or `V_obs` — every label comes strictly from exact terminal `engine::winners` + final `victory_points()` + realized post-snapshot break/stat deltas!

### 1.2 Exact Realized Target Definitions (Canonical 12-Target Schema Shared with Track #4 + Terminal Targets)

Every snapshot `s ∈ {s_a^(k), s_b^(k)}` is labeled strictly from its **own leaf-actor (`p_leaf = to_move(s)`, `p_opp = 1 - p_leaf`)** perspective, PLUS we store `leaf_sign ∈ {+1, -1}` (`+1` if `p_leaf == root_actor`, else `-1`) to align both siblings into `root_actor` perspective during pairwise training:

#### A. Terminal Value & Ranking Targets
| Field | Formula | Scale / Range | Notes |
|---|---|---|---|
| `z_win` | `+1.0` if `p_leaf` solo win, `0.0` tie, `-1.0` loss | `{-1, 0, +1}` | Exact `engine::winners` |
| `z_mgn` | `final_vp[p_leaf] - final_vp[p_opp]` | `[-120, +120]` | True VP margin |
| `z_leaf` | `(1 - w_m) * z_win + w_m * tanh(z_mgn / 20.0)` (`w_m = 0.15`) | `[-1.0, +1.0]` | Exact match to `macro_search.rs:210-226` |
| `leaf_sign` | `+1` if `p_leaf == root_actor` else `-1` | `{-1, +1}` | **Iron Law #4 sign alignment!** |
| `delta_z_root` | `leaf_sign_a * z_leaf_a - leaf_sign_b * z_leaf_b` | `[-2.0, +2.0]` | Exact unbiased root-actor CRN advantage of `a` over `b` (direct target for `L_diff`!) |
| `y_crn` | `sigmoid(delta_z_root / tau)` (**strictly `tau == tau_label`**, default `0.25`) | `(0, 1)` | Scale-consistent soft-BCE target (`0.5` on tie; zero `0.60×` gap compression!) |
| `pair_weight` | `clip(abs(delta_z_root) / 0.25, 0.10, 1.0)` | `[0.10, 1.0]` | Optional weighting for `L_rank_bce` (unweighted `1.0` required for unbiased `L_diff`!) |

#### B. Canonical 12 Unbiased Realized Recurring-Income & Development-Potential Targets (`aux_targets[12]`, `float32` — **100% Locked Identically Across Track #3 & Track #4!**)
All measured strictly over the realized post-snapshot suffix `[t_snap, t_end]` from `p_leaf`'s perspective (`me = p_leaf, op = 1 - p_leaf`), preserving exact seat-swap symmetry for Track #4 `gae.py` while linearly spanning every relative diff target (`fut_*_me - fut_*_op`) for Track #3:

| Idx | Name | Exact Realized Definition over `[t_snap, t_end]` | Norm Divisor | Post-Final-Break Behavior |
|---|---|---|---|---|
| `0` | `next_break_inc_me` | Net `Δmoney[me]` during the **1st** `BreakIncomeBegin→End` after `t_snap` | `/ 25.0` | **Exact `0.0`** if `rem_breaks == 0` |
| `1` | `next_break_inc_op` | Net `Δmoney[op]` during the **1st** `BreakIncomeBegin→End` after `t_snap` | `/ 25.0` | **Exact `0.0`** if `rem_breaks == 0` |
| `2` | `rem_total_inc_me` | Sum of net `Δmoney[me]` across **all** breaks in `(t_snap, t_end]` | `/ 75.0` | **Exact `0.0`** if `rem_breaks == 0` |
| `3` | `rem_total_inc_op` | Sum of net `Δmoney[op]` across **all** breaks in `(t_snap, t_end]` | `/ 75.0` | **Exact `0.0`** if `rem_breaks == 0` |
| `4` | `rem_breaks` | Count of completed breaks in `(t_snap, t_end]` | `/ 4.0` | **Exact `0.0`** after final break |
| `5` | `rem_turns` | `(total_turns_end - total_turns_snap)` | `/ 40.0` | Exact game-end proximity |
| `6` | `fut_appeal_delta_me` | `appeal_end[me] - appeal_snap[me]` | `/ 45.0` | Pure post-snapshot self appeal growth |
| `7` | `fut_appeal_delta_op` | `appeal_end[op] - appeal_snap[op]` | `/ 45.0` | Pure post-snapshot opp appeal growth |
| `8` | `fut_cons_delta_me` | `cons_end[me] - cons_snap[me]` | `/ 18.0` | Pure post-snapshot self conservation growth |
| `9` | `fut_cons_delta_op` | `cons_end[op] - cons_snap[op]` | `/ 18.0` | Pure post-snapshot opp conservation growth |
| `10` | `fut_vp_delta_me` | `final_vp[me] - vp_snap[me]` (incl. endgame final scoring cards!) | `/ 50.0` | Realized self development + final-card conversion |
| `11` | `fut_vp_delta_op` | `final_vp[op] - vp_snap[op]` (incl. endgame final scoring cards!) | `/ 50.0` | Realized opp development + final-card conversion |

**Why this canonical 12-target design is Red-Team proof**:
- **100% Cross-Track Parity**: Track #3 (`Vrank-M4`) and Track #4 (`M4-SponII` `gae.py`) share the exact same 12 indices, names, and divisors — enabling unified `BreakIncomeBegin/End` extraction, seamless cross-track diagnostics, and direct diff metrics (`fut_vp_delta_me - fut_vp_delta_op`, etc.).
- **Zero hand-crafted weights**: We NEVER invent a formula like `1.5 * kiosk + 0.8 * appeal`. Every target is an exact physical observable of the game rules (`BreakIncomeBegin→End`, `appeal`, `conservation`, `final_vp`).
- **Automatic endgame discounting**: Once the final break has passed (`rem_breaks == 0`), targets `0..4` drop smoothly to exact `0.0`, teaching the network *when* recurring income still matters (`T=8`, 3 breaks left) vs *when* it is worthless (`T=28`, 0 breaks left)!
- **Zero privileged leakage into `Vrank_obs`**: `Vrank_obs` predicts the exact same 12 realized targets strictly from observable `(o_state, inputs)`, learning `E[income, potential | public_obs]`.

### 1.3 Compact Storage Schema & A100 / Dedicated L4 Collection Throughput Budget

#### Storage Format (Sharded `.npz` — `5,000` Pairs = `10,000` Leaves per Shard)
Each shard `vrank_shard_XXXX.npz` stores parallel arrays of length `P` pairs (with side `0=a, 1=b` stacked as `[P, 2, ...]`, using `L_pack = min(128, max_pack_len_in_shard)`):
- **Packed `v18` State Tensors (`[P, 2, ...]`)**:
  - `scalars`: `float32 [P, 2, 429]`
  - `context`: `int16 [P, 2, 2]`
  - `packed_card_ids`: `int16 [P, 2, L_pack]`
  - `packed_set_extras`: `float16 [P, 2, L_pack, 9]` (halves disk with `< 1e-4` error on `[0, 1]` extras; verified against `f32`)
  - `packed_slot_kind`: `uint8 [P, 2, L_pack]`
  - `maps_dyn`: `uint8 [P, 2, 2, 58, 13]`
  - `maps_bid`: `int16 [P, 2, 2]`
  - `priv_sets`: `int16 [P, 2, 38]`
  - `priv_positions`: `float32 [P, 2, 38, 1]`
  - `priv_scalars`: `float32 [P, 2, 21]`
  - `pack_len`: `uint16 [P, 2]`
- **Metadata & Targets (`[P, ...]`)**:
  - `game_id`: `int32 [P]` (strict game-level train/val split key — **NEVER split within a game or deal!**)
  - `deal_seed`: `uint64 [P]` (strict deal-level split key!)
  - `decision_id`: `int32 [P]` (groups all `K_pair` worlds of the same root decision for root-level validation!)
  - `world_idx`: `uint8 [P]` (`0..K_pair-1`), `snap_horizon`: `uint8 [P]` (`8`, `14`, or `16` — enables exact `0.45 / 0.55` horizon weighting & per-horizon diagnostics!)
  - `root_turn`: `uint16 [P]`, `frame_id`: `uint8 [P]`, `map_ids`: `uint8 [P, 2]`
  - `leaf_sign`: `int8 [P, 2]`, `is_terminal`: `bool [P, 2]`
  - `z_win`: `int8 [P, 2]`, `z_mgn`: `int16 [P, 2]`, `z_leaf`: `float32 [P, 2]`
  - `aux_targets`: `float32 [P, 2, 12]`
- **Exact Disk Footprint**: `~5.9 KB` / leaf (`~11.8 KB` / pair uncompressed; `~4.8 KB` / pair compressed `.npz`). With dual `t+8` + `t+H` snapshots per rollout (yielding `~1.85×` non-terminal pairs at **zero extra rollout cost**):
  - **Pilot (`500` games, `~36,000` snapshot pairs = `~20k` `t+H` + `~16k` `t+8`)**: `~175 MB` compressed on disk.
  - **Full Dataset (`2,000` games, `~140,000` snapshot pairs)**: `~670 MB` compressed on disk (`28` shards × `~24 MB`, trivially fits in `F:\` free-space floor & checkpoints every ~1h!).
  - **Precomputed Frozen-Embedding Training Cache**: `280,000` leaves × `(v_state[256] f16 + o_state[256] f16)` = `287 MB` (with `inputs[2861] f16` + `priv_extra[789] f16` streamed/cached: `~2.0 GB` RAM; `< 1.0s/epoch` on A100, `< 2.0s/epoch` on L4!).

#### Exact Throughput & Resource Budget (Shared A100 `threads=6` AND Dedicated L4 `24 GiB`, `#60`)
Anchored directly to Track #1 `G2a` (`22.91 s/g`, `peak_vram=1.125 GiB`, `9,086 NN/dec`) & `G2b` (`46.78 s/g`, BOTH sides packed!):
- **Game-Play Collector Preset (`Light-Titan-v42`)**:
  `num_worlds=8, horizon_turns=16, max_cands=6, opening_worlds=12, opening_horizon_turns=14, endgame_worlds=12, endgame_horizon_turns=99, expand_turn_macros=2, opp_reply_cands=2, me_next_cands=0, verify_extra_worlds=0, verify_stage3_worlds=0, use_public_info_v2=True, terminal_anchor_mode=<G2_winner>, use_packed_obs=True`.
  - **Mandatory Batch-Size Scaling (`parallel_games = 128–192`, `3×–4×` higher than `Gen4_Titan`!)**: Because `Light-Titan` uses `num_worlds=8` instead of `24–48`, raising `parallel_games` to `128–192` keeps GPU `avg_bs >= 1024`, preserving peak kernel efficiency!
  - NN calls/decision drops from `9,086` (`Gen4_Titan`) → `~1,800` (`5.0×` fewer calls!).
  - Single-seat `Light-Titan` vs `Greedy` (10-map mirror & asym mix): **`~5.2 s/g`** on shared A100 (`~8–11 s/g` on dedicated L4).
  - Dual-seat `Light-Titan` vs `Light-Titan`: **`~10.2 s/g`** on shared A100 (`~16–22 s/g` on dedicated L4).
- **Post-Leaf Continuation Overhead (`K_pair = 4`, `12` subsampled close decisions/game, Stage P1 + P2)**:
  - `12 × 4 × 2 = 96` leaf trajectories/game × (`~81` Stage P1 steps + `~85` Stage P2 steps = `~166` steps/trajectory) = **`~15,936` (`~16k`) packed `PolicyOnly` states/game** (dual `t+8` & `t+H` snapshots add ZERO extra rollout steps!).
  - At `B = 2048` packed `PolicyOnly` throughput (`~90,000 states/s` A100 / `~40,000 states/s` L4): **`~0.18s GPU + ~0.37s Rust ≈ 0.55 s/g` on A100** (`< 0.7 s/g`; `~0.9 s/g` on dedicated L4!).
- **Recommended 2-Stage Collection Plan (Seeds `20310000+` ONLY — 100% disjoint from Dev `20261300` and Holdout `20261209/20261219/20262000`!)**:
  - **Stage C1 (Fast Pilot — `500` games = `350` `Light-Titan vs Greedy` + `150` `Light-Titan` mirror; 10 maps)**:
    - Yield: `~36,000` valid dual-horizon CRN pairs (`~20k` `t+H` + `~16k` `t+8`, across `500` games / `100` held-out deals).
    - Wall-clock: **`~60 min` on shared A100** (`350 × 5.75s + 150 × 10.75s ≈ 3,625s`) | **`~1.6–2.2h` on dedicated L4 (`24 GiB`)**.
    - Peak VRAM: **`<= 2.5 GiB`** (`< 11%` of L4 `24 GiB`), CPU: `<= 6` threads (shared A100) or full dedicated L4 vCPUs.
    - Immediately runs `< 5 min` offline ablation + `aux_next_break_inc_me R²` check (`v1` vs `v2` decision) before committing full collection!
  - **Stage C2 (Full Production — `+1,500` games → `2,000` games total: `1,200` `Light-Titan vs Greedy` + `800` `Light-Titan` mirror across all 10 maps, 80% mirror / 20% asymmetric)**:
    - Yield: **`~140,000–155,000` valid dual-horizon CRN pairs** (`~75–85k` `t+H` + `~65–70k` `t+8`).
    - Incremental wall-clock: **`~3.4h` on shared A100** | **`~5.5–7.5h` on dedicated L4** (checkpointed every `250–500` games so 24h runtime renewals lose zero data!).
  - **Online Dev `20261300` 100g `Gen4_Titan` Gate (`G2b` anchor = `46.78 s/g` packed BOTH sides)**:
    - **`1.30h` on shared A100** | **`~2.2–3.0h` on dedicated L4** — entire Track #3 (C1 + C2 + train + Dev 100g gate) finishes in **`~10–13h` inside ONE single 24h dedicated L4 window!**

---

## 2. `Vrank-M4` Neural Architecture, Loss & Single-Checkpoint Contract

### 2.1 Zero-Init Gated Residual Value Refiner (`max_policy_weight_diff == 0.0`)

`Vrank-M4` attaches cleanly to a **100% frozen** `FastArkNovaPPONet` (`M4 3B` + Track #2 `V_obs`):
- **Frozen Parameters** (`requires_grad = False`, excluded from AdamW & `ModelEMA`, verified post-training by exact `max_policy_weight_diff == 0.0` AND `max_base_val_weight_diff == 0.0`!):
  - Everything in `M4 3B`: `card_id`, `card_printed`, `card_context`, `word`, `set_kind`, `set_blocks`, `map_*`, `hex_gnn`, `input_norm`, `policy_trunk`, `opt_*`, `pol_*`, `action_cat`, `build_cat`, `priv_*`, `value_trunk`, `val_head`, `mgn_head`, `obs_value_trunk`, `obs_val_head`, `obs_mgn_head`, `aux_scalars`, `aux_binary`.
- **Trainable `VrankRefiner` Module** (two structurally identical, strictly weight-disjoint branches: `vrank_world` and `vrank_obs`):

```
                      ┌────────────────────────────────────────────────────────┐
                      │  FROZEN M4 3B BACKBONE (requires_grad = False)         │
                      │  _encode_state(batch) ──► inputs [B, 2861]             │
                      │    ├─► value_trunk([inputs, priv_extra]) ──► v_state [B, 256]
                      │    │     └─► (val_head, mgn_head) ──► (vw_0, vm_0)     │
                      │    └─► obs_value_trunk(inputs)           ──► o_state [B, 256]
                      │          └─► (obs_val_head, obs_mgn_head) ► (ow_0, om_0)
                      └────────────┬───────────────────────────┬───────────────┘
                                   │                           │
            ┌──────────────────────▼─────────┐       ┌─────────▼──────────────────────┐
            │  vrank_world (~0.69M–1.39M)    │       │  vrank_obs (~0.69M–1.34M)      │
            │  In: [v_state (256),           │       │  In: [o_state (256),           │
            │       (opt) inp_proj(inputs)   │       │       (opt) inp_proj(inputs)   │
            │             (192),             │       │             (192),             │
            │       (opt) priv_proj(extra)   │       │       (NEVER priv_*!!),        │
            │             (64),              │       │       base_feats (4)]          │
            │       base_feats (4)]          │       │  (opt v2: +8 public inc/pot)   │
            │  (opt v2: +8 public inc/pot)   │       │                                │
            │                                │       │  Linear(D_in -> 384) + RMSNorm │
            │  Linear(D_in -> 384) + RMSNorm │       │  2 × PreNorm-SiLU-ResBlock(384,│
            │  2 × PreNorm-SiLU-ResBlock(384,│       │      dropout=0.10)             │
            │      dropout=0.10)             │       │                                │
            │  ├─► zero-init delta_head(2)   │       │  ├─► zero-init delta_head(2)   │
            │  │     ──► (Δvw, Δvm_s) * gate │       │  │     ──► (Δow, Δom_s) * gate │
            │  └─► aux_inc_pot_head(12)      │       │  └─► aux_inc_pot_head(12)      │
            └──────────────┬─────────────────┘       └──────────────┬─────────────────┘
                           ▼                                        ▼
         vw = vw_0 + g_w * Δvw,  vm = vm_0 + 20 * g_m * Δvm_s     ow = ow_0 + g_ow * Δow, ...
         v_leaf = (1 - w_m) * clamp(vw, -1, 1) + w_m * tanh(vm / 20)
```

- **Exact Architecture Specifications**:
  - `base_feats (4)`: `[vw_0.clamp(-1.5, 1.5), (vm_0 / 20.0).tanh(), v_leaf_0, vp_lead_tanh]` — gives the residual head exact awareness of where `M4 3B` already sits (especially near `±0.8`, making saturation control trivial!).
  - **Zero-Init Residual Guarantee**:
    - `delta_head = nn.Linear(384, 2)` initialized with `weight = 0.0, bias = 0.0`.
    - Learnable scalar gates `gate_w, gate_m` initialized to `1.0` (or `tanh(param)` initialized at `0.1` with small `delta_head` init `1e-3`, Wait: **exact `weight=0, bias=0` on `delta_head` with `gate=1.0` (or fixed scale `0.5 * tanh(delta_head)` bounded to `[-0.5, +0.5]`!)**):
      - **HUGE STABILITY BONUS**: Parameterizing `Δvw = max_delta_w * tanh(raw_dw)` with `max_delta_w = 0.45` and `Δvm_s = max_delta_m * tanh(raw_dm)` with `max_delta_m = 0.75` (equivalent to `±15 VP` max margin correction!) **AND** `raw_head` zero-initialized guarantees:
        1. At epoch 0: **`Δvw == 0.0, Δvm == 0.0` BIT-EXACTLY** (`Vrank-M4 == M4 3B` identically!).
        2. Bounded residual prevents catastrophic out-of-distribution explosions on rare late-game states!
        3. Smooth gradient flow everywhere inside `(-0.45, +0.45)`.
  - **Parameter Count Breakdown**:
    - **Variant `S` (`v_state`-only, `use_inp_skip=False`)**: `260→384` (`100k`) + `2 × ResBlock(384)` (`592k`) + `heads` (`5k`) = **`0.70M` per head** (`1.40M` combined world+obs; inference cost `0.70M` active!).
    - **Variant `M` (`v_state + inp_proj`, `use_inp_skip=True`, recommended primary)**: adds `Linear(2861→192)` (`550k`) + `priv_proj(789→64)` (`51k`) = **`1.39M` (`vrank_world`) + `1.34M` (`vrank_obs`)** (only ONE head runs per `forward_value` call!).
  - **v1 vs v2 ABI Policy (Red-Team `#21` Trigger Gate)**:
    - **v1 (Default — ZERO `v18` ABI Change)**: `vrank_extra_dim = 0`. Uses 100% untouched `v18` buffers & `feature_hash`.
    - **v2 (Conditional — ONLY if v1 `aux_next_break_inc_me` Val `R² < 0.85`!)**:
      Computes an 8-dim strictly public/actor-observable sidecar vector `inc_pot_feats` directly in Rust (`encode_inc_pot_sidecar`, 0-bit zero-leak — NO opponent hidden hand/finals/deck!):
      `[appeal_inc(me)/37, appeal_inc(opp)/37, kiosk_inc(me)/15, kiosk_inc(opp)/15, flat_map_inc(me)/10, flat_map_inc(opp)/10, break_steps_left/BREAK_TRACK_2P, empty_enclosure_capacity_diff/10]`.
      Injected ONLY into `vrank_world` / `vrank_obs` input concatenation — **NEVER touches `M4 3B`'s `v18` tensors, `input_norm`, or `policy_trunk`** (`max_policy_weight_diff == 0.0` preserved!).

### 2.2 Exact Loss Formulation (Zero-Bias CRN Difference Regression + Scale-Locked Ranking + Anti-Saturation)

For a minibatch of `B_p` CRN sibling pairs `(a_i, b_i)` (with `leaf_sign_a, leaf_sign_b ∈ {+1, -1}`, `is_term_a, is_term_b ∈ {0, 1}`, and horizon weight $h_i = 0.45$ if `snap_horizon == 8` else $0.55$, matching `Gen4_Titan`'s exact `traj_val_weight = 0.45`!):

1. **Exact Search Leaf Prediction (Differentiable Proxy for `clamp`)**:
   - In inference (`run_macro_bench.py`), `v_leaf = (1 - w_m) * clamp(vw, -1, 1) + w_m * tanh(vm / 20)` (`w_m = 0.15`).
   - During training, use **straight-through soft clamp** `soft_clamp(vw) = vw.clamp(-1, 1) + 0.05 * (vw - vw.clamp(-1, 1))` so gradients don't die if base `M4 3B` starts at `|vw_0| = 1.01`, while matching `v_leaf` identically inside `[-1, +1]`!
   - Root-aligned leaf values and predicted sibling gap $\Delta \hat{v}_i = v_{\text{root}}(a_i) - v_{\text{root}}(b_i)$:
     - `v_root(a) = z_leaf_a * leaf_sign_a` if `is_term_a` else `leaf_sign_a * v_leaf(a)`
     - `v_root(b) = z_leaf_b * leaf_sign_b` if `is_term_b` else `leaf_sign_b * v_leaf(b)`
   - **Symmetry Augmentation**: Randomly swap `(a_i, b_i)` with probability `0.5` each epoch (guaranteed exact zero order bias!).

2. **Component 1 — Pairwise CRN Sibling Objective (Head-to-Head Offline Ablation of `L_diff` vs Scale-Locked `L_rank_bce`!)**:
   - **Option 1A — Unbiased CRN Difference Regression (`L_diff`, recommended primary — ZERO Jensen bias & ZERO scale distortion!)**:
     $$\mathcal{L}_{\text{diff}} = \frac{1}{\sum_i h_i} \sum_{i=1}^{B_p} h_i \cdot \text{Huber}_{\delta}\!\left(\Delta \hat{v}_i - \Delta z_{\text{root}, i}\right) \quad (\text{and pure MSE } (\Delta \hat{v}_i - \Delta z_{\text{root}, i})^2 \text{ ablated!})$$
     - **Mathematical Proof (Red-Team `[P1-T3.3]`)**: By linearity of expectation, $\arg\min_{\Delta \hat{v}} \mathbb{E}[(\Delta \hat{v} - \Delta z_{\text{root}})^2 \mid s_a, s_b] = \mathbb{E}[z_{\text{root}}(s_a) \mid s_a] - \mathbb{E}[z_{\text{root}}(s_b) \mid s_b] = V^*(s_a) - V^*(s_b)$. Unlike sigmoid-BCE, `L_diff` has **zero nonlinear Jensen bias** under binary `±1.84` single-world win/loss swings and preserves exact calibrated `V_leaf` scale compatible with `L_anchor` and `L_cal`!
   - **Option 1B — Scale-Locked Soft-BCE Ranking (`L_rank_bce`, `tau == tau_label` ALWAYS!)**:
     $$\mathcal{L}_{\text{rank\_bce}} = \frac{1}{\sum_i h_i w_i} \sum_{i=1}^{B_p} h_i w_i \cdot \text{BCEWithLogits}\!\left(\frac{\Delta \hat{v}_i}{\tau},\; \sigma\!\left(\frac{\Delta z_{\text{root}, i}}{\tau}\right)\right)$$
     - **Mandatory Scale-Lock Rule**: Whenever `L_rank_bce` is used, **$\tau$ MUST equal $\tau_{\text{label}}$ identically** ($\tau = \tau_{\text{label}} \in \{0.15, 0.25, 0.40\}$, default `0.25`), preventing the `0.60×` Bayes-optimal gap compression caused by mismatched temperatures!
   - Offline Stage 1 (`< 5 min`) races `L_diff (MSE)`, `L_diff (Huber δ=0.5)`, and `L_rank_bce (tau == tau_label)` head-to-head on unseen-deal Root Ranking Acc, Top-1 Regret, and `ΔP(|V| >= 0.8)`!

3. **Component 2 — Base-Value Anchor + Anti-Saturation Guard (`L_anchor + L_sat`, anti-`Vsharp28k`!)**:
   - **Why `L_anchor` is mathematically mandatory**: Any pairwise difference objective (`L_diff` or `L_rank_bce`) depends ONLY on `v_root(a) - v_root(b)`, leaving global offset `+c` unconstrained and (for BCE) inviting saturation `|vw| → 1.0`.
   $$\mathcal{L}_{\text{anchor}} = \frac{1}{N_{\text{nt}}} \sum_{s \in \text{non-term}} \left[ (v_w(s) - v_{w,0}(s))^2 + 0.5 \left(\frac{v_m(s) - v_{m,0}(s)}{20}\right)^2 \right]$$
   $$\mathcal{L}_{\text{sat}} = \frac{1}{N_{\text{nt}}} \sum_{s \in \text{non-term}} \text{ReLU}\!\left(|v_w(s)| - \max(|v_{w,0}(s)|,\; 0.78)\right)^2$$
   - `L_sat` **strictly penalizes pushing `|vw(s)|` deeper into the `>= 0.78` saturation tail than `M4 3B` already was**, while allowing `Vrank` to **de-saturate** overconfident states freely! Directly locks `ΔP(|V| >= 0.8) <= +3.0%`!

4. **Component 3 — Realized Terminal Calibration Loss (`L_cal`, light level anchor)**:
   $$\mathcal{L}_{\text{cal}} = \frac{1}{N_{\text{nt}}} \sum_{s \in \text{non-term}} \left[ \text{Huber}_{\delta=0.5}(v_w(s), z_{\text{win}}(s)) + 0.5\,\text{Huber}_{\delta=0.5}\!\left(\frac{v_m(s)}{20}, \frac{z_{\text{mgn}}(s)}{20}\right) \right]$$

5. **Component 4 — Unbiased Realized Recurring-Income & Development-Potential Aux Loss (`L_aux`, Canonical 12 Targets)**:
   $$\mathcal{L}_{\text{aux}} = \frac{1}{N_{\text{nt}}} \sum_{s \in \text{non-term}} \frac{1}{12} \sum_{k=0}^{11} \text{Huber}_{\delta=0.5}\!\left(\hat{u}_k(s),\; u_k^{\text{realized}}(s)\right)$$

6. **Total Loss**:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pair}} + \lambda_{\text{anc}} \mathcal{L}_{\text{anchor}} + \lambda_{\text{sat}} \mathcal{L}_{\text{sat}} + \lambda_{\text{cal}} \mathcal{L}_{\text{cal}} + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}} \quad (\mathcal{L}_{\text{pair}} \in \{\mathcal{L}_{\text{diff}},\; \mathcal{L}_{\text{rank\_bce}}\})$$
   - Default starting weights: `λ_anc = 0.50`, `λ_sat = 2.0`, `λ_cal = 0.25`, `λ_aux = 0.30` (swept in `< 5 min` on precomputed embeddings!).
   - For **`Vrank_obs`** (simultaneously trained with **disjoint optimizer param group**, zero shared weights with `vrank_world`): exact same `L_total` using `o_state / inputs` + optional `+ 0.25 * MSE(v_obs_leaf, v_world_leaf.detach())` distillation from the improved `Vrank_world`!

### 2.3 Exact Single-Checkpoint Contract (`model_ppo.py` ↔ `eval_ladder.py` ↔ `run_macro_bench.py` ↔ `MacroSearch v4.2`)

To ensure **100% seamless compatibility** with existing checkpoints, ZERO silent bypasses across all 3 value inference paths (`[P1-T3.1]`), and effortless single-checkpoint A/B testing:
1. **Backward-Compatible `FastArkNovaPPONet` Extension (`python/ppo/model_ppo.py`)**:
   - Add optional constructor kwarg `vrank_cfg: dict[str, Any] | None = None` (default `None` — omitted from `self.cfg` when `None`, so all existing checkpoints keep bit-identical `cfg`, `state_dict()`, and `PPO_NET_SCHEMA_VERSION`!).
   - When `vrank_cfg` is provided (e.g. `{"enabled": True, "hidden": 384, "blocks": 2, "use_inp_skip": True, "inp_dim": 192, "priv_dim": 64, "max_delta_w": 0.45, "max_delta_m": 0.75, "extra_dim": 0, "aux_dim": 12}`):
     - Instantiates `self.vrank_world` and (when `self.use_obs_value`) `self.vrank_obs`.
     - Adds runtime toggle `self.apply_vrank: bool = True` (allowing a **SINGLE checkpoint** to be evaluated with `apply_vrank=False` == exact unmodified `M4 3B` vs `apply_vrank=True` == `Vrank-M4`!).
   - **Single Unified Value Helper `model._apply_value_heads(batch, cards, inputs, *, obs_only=False) -> (vw, vm, state_for_aux)` (Fixing `[P1-T3.1]` Silent Bypass!)**:
     - Add `_encode_value_state_with_extra(batch, cards, inputs) -> (v_state, priv_extra)` (with `_encode_value_state` delegating to it so `extra = self.priv_norm(...)` is NEVER recomputed!).
     - Inside `_apply_value_heads(...)`:
       1. Enforces P0-SAFETY `ValueError` guard on `obs_only=True` without `obs_value_trunk`.
       2. Computes base `(vw_0, vm_0)` from frozen `val_head / mgn_head` (or `obs_val_head / obs_mgn_head`).
       3. If `self.apply_vrank` and the matching `vrank_obs` / `vrank_world` module is present: adds bounded residual `(Δvw, Δvm)` (with `vrank_obs` NEVER seeing `priv_extra`!) and returns `(vw_0 + Δvw, vm_0 + Δvm, state_for_aux)`.
     - **ALL THREE inference call sites MUST route through `_apply_value_heads`** (zero direct `val_head / obs_val_head` calls anywhere in inference!):
       1. `model.forward_value(...)` (`model_ppo.py:1750-1783`),
       2. `model.forward_act(..., need_value=True)` (`model_ppo.py:1746-1748`),
       3. `_forward_packed_policy_value(...)` (`run_macro_bench.py:192-201` — explicitly patched alongside optional CLI/job flag `"apply_vrank": true/false`!).
     - **`forward_act(..., need_value=False)` NEVER calls `_apply_value_heads` or `vrank_*`** → ZERO overhead on `98.2%` `PolicyOnly` batches and **exact `0.0` policy logit diff guaranteed!**
   - **Mandatory Checkpoint Integrity & 3-Path Parity Verification on Save (`train_vrank.py` + pytest)**:
     Before writing `ema_3000M_vrank.pt`, runs unconditional automated self-check asserting:
     1. `max_policy_weight_diff == 0.0` vs `/ema_3000M.pt` across EVERY non-`vrank_*` tensor;
     2. `max_policy_logit_diff == 0.0` on a live 64-state batch;
     3. `v_obs_priv_leak == 0.0` under adversarial `priv_*` scramble while `v_world_sens > 1e-4`;
     4. **3-Path Exact Parity (`[P1-T3.1]`)**: Under `apply_vrank=True` (with non-zero weights), `forward_act(need_value=True)` == `forward_value(obs_only=False)` to `<= 1e-6` AND `_forward_packed_policy_value` == `_forward_packed_value_only` to `<= 1e-6` for BOTH `obs_only=False` and `obs_only=True`;
     5. `load_ppo_checkpoint("ema_3000M_vrank.pt", strict=True)` round-trips cleanly.

---

## 3. Exact Ablation Plan & Falsifiable Go/No-Go Gates

### 3.1 Stage 1: Fast Offline Ablation Matrix (`< 5 min` on Precomputed Frozen Embeddings, Unseen-Deal Val Split)

Split strictly by `deal_seed` (`80%` train / `20%` unseen-deal val — ZERO shared deals or games!).
Evaluate EVERY arm on the **unseen-deal validation set** on 6 diagnostic metrics (**reported BOTH combined `0.45*(t+8) + 0.55*(t+H)` AND separately for `t+8` vs `t+H`**):
1. **Per-Pair Sibling Ranking Acc & AUC** (on decisive pairs `|Δz_root| >= 0.25`, vs `M4 3B` baseline!).
2. **Root-Decision Majority Ranking Acc** (aggregating `mean_k(v_root(a) - v_root(b))` across all `K_pair = 4` CRN worlds of each unseen decision vs `mean_k(Δz_root)` — directly mirrors `MacroSearch`!).
3. **Top-1 Regret (`Δz_lost`)**: Expected true terminal `z_root` lost when picking `argmax(v_root)` vs oracle `argmax(z_root)` on close decisions (lower = better!).
4. **Tail Saturation Shift `ΔP(|V| >= 0.8)`** (anti-`Vsharp28k` hard guard: MUST be **`<= +3.0%`**!).
5. **Global Calibration `ECE` & `Brier`** on unseen leaves (hard guard: **`ECE <= 2.5%`**, no Brier degradation!).
6. **Auxiliary Income & Potential `R²`** (`next_break_inc_me`, `rem_total_inc_me`, `rem_breaks`, `fut_vp_delta_me`, and derived diff `fut_vp_delta_me - fut_vp_delta_op` — triggers `v2` sidecar ONLY if `next_break_inc_me R² < 0.85`!).

| Arm | Architecture | Loss Terms | Hyperparams | Scientific Question Answered |
|---|---|---|---|---|
| **Base** | Unmodified `M4 3B` (`apply_vrank=False`) | — | — | Exact baseline ranking Acc/AUC (`t+8` & `t+H`), `P(\|V\|>=0.8)`, ECE |
| **A0** | `Variant S` (`0.70M`, `v_state`-only) | `L_diff (Huber) + L_anc + L_sat + L_cal + L_aux` | `λ_anc=0.5, δ=0.5` | Does `v_state` alone carry enough signal, or is `inp_proj` needed? |
| **A1** | `Variant M` (`1.39M`, `v_state + inp_proj`) | `L_diff (Huber) + L_anc + L_sat + L_cal` (**NO `L_aux`**) | `λ_anc=0.5, δ=0.5` | Pure CRN difference-regression gain without income/potential aux |
| **A2a** | `Variant M` (`1.39M`, `v_state + inp_proj`) | **`L_diff (Huber / MSE)`** `+ L_anc + L_sat + L_cal + L_aux` | `λ_anc=0.5, δ∈{0.5,∞}, λ_aux=0.3` | **Primary zero-Jensen-bias CRN difference regression + 12-target aux!** |
| **A2b** | `Variant M` (`1.39M`, `v_state + inp_proj`) | **`L_rank_bce (tau == tau_label)`** `+ L_anc + L_sat + L_cal + L_aux` | `τ=τ_label∈{0.15,0.25,0.40}, λ_aux=0.3` | Direct head-to-head vs `A2a` (scale-locked BCE vs unbiased `L_diff`) |
| **A3** | `Variant M` (`1.39M`) | `L_rank_bce` ONLY (`λ_anc=0, λ_sat=0`) | `τ=τ_label=0.25` | Sanity check reproducing `Vsharp28k` saturation blowup (`ΔP(\|V\|>=0.8) >> +3%`) |
| **A4** | `Variant M` (`1.39M`) | Winning `L_pair` sweep (`λ_anc ∈ {0.25, 0.5, 1.0}`, dual-snap vs 50/50 stratified) | Grid (~9 runs, `< 3 min`) | Optimal ranking-vs-saturation Pareto point & horizon sampling |
| **A5 (cond.)** | `Variant M + v2 8-dim public sidecar` | Best from `A4` | Triggered **ONLY** if `A2` `aux_next_break_inc_me R² < 0.85` | Tests explicit income/kiosk/break sidecar without touching `v18` policy |

### 3.2 Stage-Gated Promotion Ladder (Strict Go/No-Go Criteria — Shared A100 & Dedicated L4 Timings)

| Gate | Scope & Budget (A100 \| Dedicated L4) | Hard PASS Criteria (ALL Must Hold) | Action on FAIL |
|---|---|---|---|
| **Gate T3-0 (Pilot Data & `v1/v2` Probe)** | `500` games (`~36k` dual-horizon pairs; `~60 min` A100 \| `~1.6–2.2h` L4; seeds `20310000+`) | `trunc_pair_rate < 1%`; `sub_opt_mismatch == 0`; `0` NaN/Inf; `decisive_pair_frac >= 35%`; post-final-break `rem_breaks==0` verified `next_break_inc_me==0.0` on 100% of late leaves; best `A2a/A2b` beats `Base` on unseen-deal Root Ranking Acc by **`>= +1.5%`** (positive on BOTH `t+8` and `t+H`!) AND `ΔP(\|V\|>=0.8) <= +3.0%`. | If `ΔAcc < +1.0%` on pilot pairs, diagnose label noise / increase `K_pair` or STOP before spending full collection budget! |
| **Gate T3-1 (Full Training & Safety Verification)** | `2,000` games (`~140k` dual-horizon pairs; `+3.4h` A100 \| `+5.5–7.5h` L4 + `< 5 min` train) | Unseen-deal Root Ranking Acc **`>= +2.0%`** over `M4 3B` (positive on both `t+8` & `t+H`); Top-1 Regret reduced **`>= 8%`**; **`ΔP(\|V\|>=0.8) <= +3.0%`**; `ECE <= 2.5%`; **`max_policy_weight_diff == 0.0`**; **`max_policy_logit_diff == 0.0`**; **`v_obs_priv_leak == 0.0`**; **3-path parity `<= 1e-6`**. | Tune `λ_anc / λ_sat` (if saturation failed) or trigger `A5 v2` (if `aux_next_break_inc_me R² < 0.85`). |
| **Gate T3-2 (Dev `20261300` Online Search Gate)** | **100g (50 paired deals) 10-map mirror** `M4 3B + Vrank-M4` vs unmodified `M4 3B` (BOTH `MacroSearch v4.2 Gen4_Titan`, packed; `1.30h` A100 \| `~2.2–3.0h` L4) | Direct Paired H2H: **`Paired VP >= +2.0 VP` AND `p < 0.05`** (reported with 95% CI, Pitfall #6 `>= 25` deals); `fail=0, trunc=0`; wall-clock latency ratio **`<= 1.03×`** vs unmodified `M4 3B`; zero behavioral degradation (`avg_vp`, `avg_turns`, `kiosk_avg`, `projects_avg` healthy). Also run 20-deal `Vrank_obs` (`a_obs_value=True`) sanity check confirming improvement over Track #2 `ema_3000M_vobs_dev.pt`. | **HARD STOP / NO-SHIP** if Dev `20261300` `< +2.0 VP` or `p >= 0.05` (do NOT burn Holdout!). Inspect per-phase (`T<=12 / 13-24 / >=25`) & per-map VP breakdown. |
| **Gate T3-3 (One-Shot Sacred Holdout)** | **`20261209` (50 deals = 100g)** + **`20262000` (50 deals = 100g)** 10-map `Gen4_Titan` vs unmodified `M4 3B` (`2.60h` A100 \| `~4.4–6.0h` L4; ONLY run ONCE after T3-2 passes!) | Combined 200g Holdout: **`Paired VP > +1.5 VP` (`p < 0.05`)**, `fail=0, trunc=0`, positive across majority of 10 maps. | Reject promotion; retain `M4 3B` + `MacroSearch v4.2` as champion. |

### 3.3 Explicit Risk Register & Historical Dead-End Guardrails

| Historical Dead-End / Risk | Concrete Failure Mode | Exact Mitigation Built into `Vrank-M4` |
|---|---|---|
| **Sprint 4B `Vsharp28k` Saturation Collapse** | Value head saturates to `±0.95` on both siblings → `ΔV ≈ 0`, search loses `-4% WR` on Holdout | Zero-init bounded residual (`max_delta_w=0.45`) + explicit `L_anchor` + one-sided `L_sat` hinge (`> 0.78`) + hard gate `ΔP(\|V\|>=0.8) <= +3.0%` |
| **Silent Inference Bypass (`[P1-T3.1]`)** | `_forward_packed_policy_value` (`run_macro_bench.py:192-201`) & `forward_act(need_value=True)` call `val_head` directly, silently skipping `vrank_*` | All 3 paths route through single `model._apply_value_heads(...)` + mandatory `<= 1e-6` 3-path parity test |
| **`t+8` TD Anchor Shift (`[P1-T3.2]`)** | `Gen4_Titan` puts 45% weight on `t+8` (`traj_val_turn=8`), leaving `t+16`-only training out-of-distribution | Dual `t+8` & `t+H` snapshots along the same rollout (zero extra steps!) with exact `0.45/0.55` horizon weighting |
| **Temperature Mismatch / Jensen Bias (`[P1-T3.3]`)** | `τ != τ_label` compresses sibling gaps (`0.60×`); single-world win/loss sigmoid saturates & fights `L_anchor` | Primary unbiased **`L_diff`** (zero Jensen bias by linearity of expectation) raced head-to-head against strictly scale-locked `L_rank_bce (τ == τ_label)` |
| **Circular / Self-Confirming Leaf Labels** | Training value head on `MacroSearch`'s own backed-up `Q` values simply distills `M4 3B`'s own biases | Stage P2 continues both leaves purely with frozen `PolicyOnly` rollouts to exact `state.over == true` (ZERO value calls in labeling!) |
| **Selection-Bias / Winner's Curse on Trigger Worlds** | Reusing the exact worlds that triggered `\|Q(a)-Q(b)\| <= 0.14` biases CRN labels | Spawns `K_pair=4` **fresh** CRN worlds from an independent `det_seed_base` for every captured close decision |
| **Iron Law #4 Sign-Flip Bug** | Sibling leaf `s_a` has `to_move == root_actor` while `s_b` has `to_move == 1 - root_actor` | Explicit `leaf_sign_a, leaf_sign_b ∈ {+1, -1}` stored per leaf and applied before computing `v_root(a) - v_root(b)` |
| **Heuristic Ceiling (`v5.1` Dead-End)** | Hand-crafted income formulas over-value income after final break & break on map/sponsor edge cases | 100% realized physical targets (Canonical 12-Target Schema shared with Track #4) via `BreakIncomeBegin→End` (automatically exact `0.0` after final break!) |
| **Policy Degradation / Silent `V_obs` Leak** | Critic gradients shift frozen `M4 3B` policy or `V_obs` leaks `priv_*` | Entire `M4 3B` backbone frozen (`max_policy_weight_diff == 0.0`); `vrank_obs` physically isolated from `priv_*` (`v_obs_priv_leak == 0.0`) |
| **Over-Budget / 24h Dedicated L4 Cutoff Risk** | Collecting 2,000 games before verifying signal wastes GPU hours | Mandatory Stage C1 Pilot (`500g`, `~1.6–2.2h` L4 / `60m` A100) + `< 5 min` offline ablation before Stage C2; full Track #3 fits in ONE 24h L4 window (`~10–13h`, sharded every 250–500g!) |
