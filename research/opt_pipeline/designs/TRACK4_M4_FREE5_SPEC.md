# Track #4 Technical Specification (`M4-Free5`): True Real-Time "Full 5-Choose-≤4 Free-Order" Upgrade Policy

> **Status**: Design Spec (Ready for Red-Team Audit; strictly inside `opt_pipeline/designs/`, zero edits to staged code, zero GPU touch)  
> **Owner**: `train-arch-audit` (`#147`)  
> **Companion Rust & Search Spec**: `designs/TRACK4_FREE5_SEARCH_SPEC.md` (`engine-search-audit`, `#150`, 100% ABI-locked)  
> **Base Checkpoint**: `M4 3B` (`r2_m4_10map_3b/ema_3000M.pt`, 10.9M params, `v18`, scalar MSE, `sha256=1788a797c32c`) + Live Track #4 Stage A2 `M4-SponII` Specialist (`E_S_A2`, `#146`)  
> **Live Empirical Foundation**:
> - `#142` (`W2@1w` Probe, `plan2a/plan6a`, 200g): `mean_dQ = -0.2804 ± 0.0160 (-4.49 VP)`, only `2.83% > +0.5 VP` → `SKIP_TIER2_STAY_WITH_UPGRADES`.
> - `#146` (Stage A1 `350M` pure mirror `forbid=build` + Stage A2 `350M` vs `M4 3B`): Stage A1 reached `Build II = 0.0%`, `Sponsors II = 93.1%`, `ev=0.899`, `pol_frob: 65.79 → 66.53` (`+1.1%` drift), and **before ever seeing a `Build II` opponent** scored `78.75% (+19.74 VP)` vs `500M`, `60.0% (+10.51 VP)` vs `1B`, `57.5% (+1.44 VP)` vs `2B`, and `45.0% (-1.89 VP)` vs `3B` (**`plan3a` ALREADY `55.0% (+3.20 VP)`!**). Live Stage A2 vs `M4 3B` immediately reached `52.6%–57.6%` WR.

---

## 0. Why Upgrade from Binary Stage B (`E_B` vs `E_S`) to `M4-Free5`?

| Limitation of Binary Stage B (`B2 M4-Cond`) | How `M4-Free5` Solves It Fundamentally |
|---|---|
| Locks archetype at Turn 0 (`SetupKeep`) into **2 rigid 4-card subsets**: `An+Bu+Ca+As` (`z=1`) vs `An+Ca+As+Sp` (`z=2`) | Single native `M4` `v18` network chooses dynamically **at every upgrade frame** across **all 5 Drop-1 subsets** (including **`Bu+Sp` co-existing**: `drop Ca`, `drop As`, `drop An`), **all 5 first-upgrade orders**, and **`≤3`-upgrade fast-finish tempos**! |
| **Never learns `(Build II = 1, Sponsors II = 1)` co-existence** (`drop Cards` / `drop Assoc` / `drop Animals` — key top-BGA human lines on sponsor/map-rich boards!) | Phase 1 Drop-1 curriculum (`forbid ∈ {Ca, As, An}` = `30%` of episodes, `60M` decisions / `~330k` seats!) explicitly forces fluent `(Bu=1, Sp=1)` co-adaptation inside the shared `M4` backbone! |
| Requires `style_emb` FiLM + Turn-0 router + dual-rollout selector at inference (`MacroSearch` ABI overhead) | **Zero inference conditioning** (`curr_film_*` strictly stripped after Phase 2 `100% FREE` consolidation) → **100% drop-in vanilla `M4 3B` `v18` checkpoint** (`0` extra params, `0` drift on `CudaGraphPolicyRunner` / `MacroSearch v4.2–v4.3` / `Vrank-M4`)! |
| Cannot adapt upgrade order mid-game to Turn 2–12 draws / display flips / opponent breaks | Real-time state-conditional choice on `Frame::Upgrade` & `UpgradeOrWorker`, natively amplified by `#150 §2` `force_expand_all_upgrades` (`+4.4%–6.1%` cost) and optional `#150 §3` Upgrade-Frame-Only Unbiased ExIt! |

---

## 1. Per-Episode Stochastic Upgrade Curriculum & Exact Conditioning Architecture

### 1.1 Canonical 5-Bit Mask ABI (100% Locked with `TRACK4_FREE5_SEARCH_SPEC.md` `#150 §1.1`)

Verified verbatim against `arknova-core::ids::ActionKind::ALL` (`ids.rs:64-70`), `arknova/tables.py:3`, `encode.py:88, 630-632`, `model_ppo.py:1181, 1354`, and live Stage A1 telemetry (`#146`):

| Action Idx `a` | Bit (`1 << a`) | `ActionKind` | `encode.ACTION_WORD_IDS[a]` | `scalars` Me `upgraded` Idx | `scalars` Opp `upgraded` Idx |
|---:|---:|---|---:|---:|---:|
| `0` | `0x01` | `animals` (`An`) | `0` | `10` | `_W + 10` |
| `1` | `0x02` | `build` (`Bu`) | `1` | `15` | `_W + 15` |
| `2` | `0x04` | `cards` (`Ca`) | `2` | `20` | `_W + 20` |
| `3` | `0x08` | `association` (`As`) | `3` | `25` | `_W + 25` |
| `4` | `0x10` | `sponsors` (`Sp`) | `4` | `30` | `_W + 30` |

where `_W = int(encode._PLAYER_SCALAR_WIDTH)` (`model_ppo.py:1181`).

**Rust `PpoVecEnv` Emission Contract (`#150 §1.2`)**:
When `emit_curriculum_meta == true`, `PpoVecEnv` samples per-seat disjoint 5-bit masks `(seat_forbid_mask: [u8; 2], seat_first_upg: [u8; 2])` deterministically via `PpoSlot::mix_u64` on `new()` and `reset_game()` (never touching `GameState.rng`, preserving 90/90 Oracle `0.0` parity) and emits **4 compact `uint8` 1D arrays** aligned to `actor = to_move(&state)` across **ALL 3 entrypoints**:
1. `InitialEncodeMeta` (`encode_initial_into`) — `len = n_l`
2. `StepMeta.next` (`step_and_encode_*`, saved in `pending_overflow_meta` for `BufferTooSmall` idempotency) — `len = n_l`
3. **`BootstrapMeta` (`encode_all_for_bootstrap_into`)** — `len = n_envs` (**MANDATORY**: eliminates `horizon=32` `V_world(S_T)` bootstrap curriculum mismatch!)

The 4 emitted keys are:
- `slot_forbid_mask: u8` (`my = seat[actor]` Drop-1 forbid bitmask, `0x00` or `1 << a`)
- `slot_first_upg: u8` (`my = seat[actor]` First-Upgrade force bitmask, `0x00` or `1 << a`)
- `opp_forbid_mask: u8` (`opp = seat[1-actor]` Drop-1 forbid bitmask; **`0x00` in `VsOpponent`**, exact opponent seat mask in `SelfPlay`)
- `opp_first_upg: u8` (`opp = seat[1-actor]` First-Upgrade bitmask; **`0x00` in `VsOpponent`**, exact opponent seat mask in `SelfPlay`)

**Disjoint Curriculum Partition (Phase 1a Default)**:
For each sampled learner seat, exactly one of 11 mutually exclusive regimes is drawn (`forbid & first_upg == 0` ALWAYS):
- **`FREE`** (`35%`): `(forbid = 0x00, first_upg = 0x00)` — full unconstrained 5-choose-≤4 play (`<4`-upgrade fast tempos emerge organically!).
- **`Drop-1(a)`** (`10% × 5 = 50%`): `(forbid = 1 << a, first_upg = 0x00)` for `a ∈ {An, Bu, Ca, As, Sp}` — specifically:
  - `forbid = Bu` (`10%`): maintains/refines `Sponsors II` (`An+Ca+As+Sp`)
  - `forbid = Sp` (`10%`): maintains `Build II` (`An+Bu+Ca+As`)
  - **`forbid = Ca` (`10%`), `forbid = As` (`10%`), `forbid = An` (`10%`)**: **30% combined** directly unlocks **`(Build II = 1, Sponsors II = 1)` co-existence** (`An+Bu+As+Sp`, `An+Bu+Ca+Sp`, `Bu+Ca+As+Sp`)!
- **`First-Upg(a)`** (`3% × 5 = 15%`): `(forbid = 0x00, first_upg = 1 << a)` for `a ∈ {An, Bu, Ca, As, Sp}` — forces card `a` ONLY at `upg_cnt == 0`, then releases all masks (`FREE`) for upgrades 2, 3, 4 so the agent learns fluent trajectories out of all 5 first-upgrade orders (`Ca-1st`, `As-1st`, `Sp-1st`, `An-1st`, `Bu-1st`)!

*Pitfall #3 Check on `SelfPlay` vs `VsOpponent`*:
- In **`SelfPlay` (`50%` of slots, `curriculum_mirror_sp=False`)**: Seat 0 & Seat 1 draw independently (natural cross-archetype sparring: `Bu+Sp` vs `FREE`, `Sp-1st` vs `An-1st`, `forbid=Ca` vs `forbid=Bu`!), with exact aggregate `50.0%` WR symmetry and exact `(my, opp)` observability in `V_world`/`V_obs`.
- In **`VsOpponent` (`50%` of slots: `25% M4 3B + 25% E_S_A2`)**: frozen opponent ALWAYS runs its own checkpoint mask (`()` for `M4 3B`, `("build",)` for `E_S_A2`, `opp_* = 0x00`). Even if the hardest handicap `forbid=An` (`10%` of `VsOpp` = `5%` of total) scores `~25%` WR vs `M4 3B`, it lowers aggregate `VsOpp` WR by only `~2.5%` (`~50% → ~47.5%`, safely above Pitfall #3's `32%` floor!), while `forbid=Ca`/`forbid=As` (`Bu+Sp`) actively learn to **beat** `M4 3B` and `E_S_A2` directly! *(Safety valve: if per-slice diagnostic logs show `forbid=An` `VsOpp` WR `< 20%`, `--curr-vs-opp-drop1-scale` can optionally zero `forbid=An` on `VsOpp` slots while keeping it full `10%` in `SelfPlay`.)*

---

### 1.2 Dual-Side Per-Row Masking in `_score_options_common` & `_score_options_train_core`

Extending the already-verified `U3a` dual-side mask (`model_ppo.py:1808-1827, 1957-1970`) from static `self._forbid_upg_word_ids` to per-row bitmasks `row_forbid_mask: uint8[B]` and `row_first_upg: uint8[B]`:

#### A. Exact Branchless GPU Mask Construction (Zero Scalar-Index Fragility!)
1. **Unpack `[B]` `uint8` bitmasks → `[B, 5]` bool masks**:
   ```python
   # _BIT_SHIFTS = tensor([0, 1, 2, 3, 4], dtype=torch.uint8) registered non-persistent buffer
   row_forbid_bits = ((row_forbid_mask.unsqueeze(1) >> self._bit_shifts) & 1).to(torch.bool)  # [B, 5]
   row_first_bits = ((row_first_upg.unsqueeze(1) >> self._bit_shifts) & 1).to(torch.bool)     # [B, 5]
   ```
2. **Exact `upg_cnt == 0` Detection Bijection (`engine.rs:1342-1358`)**:
   - In Ark Nova, `upgrade_options(state, p)` returns all un-upgraded `ActionKind::ALL` cards when `upgrade_count() < 4` (else `[Skip]`).
   - Therefore, on BOTH `Frame::Upgrade` (`engine.rs:988`) and `Frame::UpgradeOrWorker` (`engine.rs:989-996`):
     $$\text{player.upgrade\_count()} == 0 \iff \sum_{j:\,\text{owner}[j]=r} \mathbf{1}\big[w_0[j] == \text{WORD\_UPGRADE\_ID}\big] == 5$$
   - Computed branchlessly from `ow[:, 0]` alone:
     ```python
     is_upg_opt = ow[:, 0] == self._word_upgrade_id
     # act_match: [M, 5] already computed at model_ppo.py:1780! (w1[:, None] == self.action_word_ids[None, :])
     # act_idx:   [M]    in 0..4, valid whenever (is_upg_opt & has_act)
     n_upg_per_row = torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
         0, owner, is_upg_opt.to(torch.int32)
     )
     is_first_upg_row = (n_upg_per_row == 5) & (row_first_upg != 0)  # [B], active ONLY at upg_cnt == 0!
     ```
3. **Drop-1 Mask (`row_forbid_bits`)**:
   - `opt_forbid = is_upg_opt & has_act & row_forbid_bits[owner, act_idx]`
   - **Mathematical Non-Emptiness Proof (`engine.rs:1344`)**: whenever any `ActionKey::Upgrade(*)` is offered, `upgrade_count() <= 3`, guaranteeing `>= 5 - 3 = 2` un-upgraded cards exist. Since `row_forbid_bits[r]` has popcount `<= 1`, masking a forbidden card ALWAYS leaves **`>= 1` legal `ActionKey::Upgrade(b != a)`** in `Frame::Upgrade` (and `>= 1` upgrade + optional `ActionKey::Worker` in `Frame::UpgradeOrWorker`). When `upgrade_count() == 4`, `upgrade_options` emits `[Skip]` (no `w0 == WORD_UPGRADE_ID`), so `opt_forbid` is strictly all-`False`. **Zero interaction with `<4`-upgrade fast finishes** (the game simply ends naturally without taking a 4th upgrade).
4. **First-Upgrade Mask (`row_first_bits`) & Explicit `UpgradeOrWorker` `Worker` Analysis**:
   - At `Frame::UpgradeOrWorker` with `upg_cnt == 0` (`engine.rs:989-996`), the legal option set is `{Upgrade(An), Upgrade(Bu), Upgrade(Ca), Upgrade(As), Upgrade(Sp), Worker}` (`6` options when `workers < 4`).
   - **Critical Edge Case (Cold-Logit `Worker` Evasion)**:
     - If we mask ONLY the other 4 `Upgrade(b != a)` and leave `Worker` unmasked (`{Upgrade(a), Worker}`), consider a rare card like `Association` or `Cards` (or `Sponsors` if warm-started directly from `M4 3B`): if `logit(Worker) > logit(Upgrade(a))` early in Phase 1, the policy will pick **`Worker`** at `UpgradeOrWorker` to evade `First-Upg(a)` — burning the 2-shield bonus on `-4.49 VP` `W2@1w` (`#142`) while leaving `upg_cnt == 0` so the *next* upgrade frame still forces `a`!
     - Conversely, if we **also mask `ActionKey::Worker` (`w0 == WORD_WORKER_ID`) strictly on `is_first_upg_row` rows** (i.e., ONLY on the 15% `First-Upg` episodes at `upg_cnt == 0`, NEVER on `Drop-1` or `FREE`!):
       - Because `is_first_upg_row` requires `n_upg_per_row == 5` AND `row_first_bits[r]` has popcount `1` (one of the 5 `ActionKind`s), **`ActionKey::Upgrade(a)` is mathematically guaranteed to be present in row `r`'s options!**
       - Thus masking `{Upgrade(b != a)} ∪ {Worker}` leaves **exact `n_unmasked == 1` (`Upgrade(a)`)** in BOTH `Frame::Upgrade` AND `Frame::UpgradeOrWorker`!
       - **Zero Spurious Gradient on Forced Frame**: when `n_unmasked == 1`, `logp[a] == 0.0`, `exp(new_logp - old_logp) == 1.0`, `entropy == 0.0`, `z_raw == 0.0` (via `(v_cnt_raw >= 2.0).float()` at `model_ppo.py:1968`), and **`∂logp/∂θ == 0.0` identically**! Zero `W2@1w` evasion, zero forced-action bias, while 100% of Turns 1–33 after `Upgrade(a)` receive full unbiased PPO gradients teaching fluent play out of `a`-first!
   - **Exact Combined Per-Option Mask** (with optional toggle `first_upg_mask_worker: bool = True`, default `True` — flagged for `@red-team-2` to harmonize with `#150 §1.3`):
     ```python
     # First-Upg: mask Upgrade(b != a), AND (when first_upg_mask_worker=True) mask Worker at upg_cnt == 0!
     opt_first_row = is_first_upg_row.index_select(0, owner)
     opt_not_target_upg = is_upg_opt & has_act & (~row_first_bits[owner, act_idx])
     opt_first_mask = opt_first_row & (
         opt_not_target_upg | (is_worker_opt if self.first_upg_mask_worker else False)
     )
     forbid_mask = static_forbid_mask | opt_forbid | opt_first_mask
     # Branchless GPU safety guard (inherited from U3a): NEVER mask all legal options of any row!
     n_unmasked = torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
         0, owner, (~forbid_mask).to(torch.int32)
     )
     forbid_mask = forbid_mask & (n_unmasked.index_select(0, owner) > 0)
     valid_opt = ~forbid_mask
     raw_logits_eff = raw_logits.masked_fill(forbid_mask, -1e30)
     ```
   - **Exact `U3a` Finite-Grad & Ratio-1.0 Inheritance (`model_ppo.py:1957-1970`)**:
     - `_score_options_train_core` activates its verified `valid_opt`-filtered `r_mean_det / r_shift / neg_plogp / z_raw` branch whenever `self._has_forbid_mask or has_row_curr_mask` — guaranteeing `bf16` + `fp32` finite grads (zero `-1e30` overflow!), `ratio == 1.0 ± 1e-6` at update 0, and `grad == 0` on all masked options!
   - **`torch.compile` Zero-Recompile Safety**:
     - When `row_forbid_mask is None` and `row_first_upg is None` (standard runs, Phase 2 `100% FREE`, inference, `CudaGraphPolicyRunner`): dispatch through the existing untouched `_score_options_act_core` / `_score_options_train_core` (exact `0.0` drift!).
     - When curriculum masks are passed (Phase 1): dispatch through a single dedicated compiled graph `_score_options_act_core_curr` / `_score_options_train_core_curr` taking `(row_forbid_mask: Tensor[B], row_first_upg: Tensor[B])` as regular tensor inputs — **ONE single Dynamo compilation covers all 11 regimes + Phase 1b annealing down to `(0, 0)` with ZERO recompilations!**

---

### 1.3 Value-Only Exact-Markov Curriculum Conditioning (`curr_film_val` + `curr_film_obs`, ZERO `curr_film_pol`!)

This is the core architectural safeguard answering BOTH `#147` item 1(a)-(b) and `#149` Check #2:

#### A. Why `policy_trunk` MUST NOT Receive Curriculum Conditioning (`curr_film_pol = NONE`)
1. **Structural Elimination of Shortcut Leakage**: If `policy_trunk` received `curr_cond`, it could store `(Bu=1, Sp=1)` play (learned during `forbid=Ca` or `forbid=As`) inside the `curr_film_pol(forbid_Ca)` modulation vector instead of inside the native `v18` weights reading `scalars[:, 10,15,20,25,30]`. When Phase 2 removes `curr_cond` (`100% FREE`), those skills would vanish!
2. **Guaranteed 100% Downstream Transfer into `FREE`**: With **ZERO `curr_film_pol`**, `policy_trunk` sees **ONLY standard `v18` inputs** (which already encode all 5 `upgraded` flags for both players in `scalars`!). Every mid/late-game skill mastered in `forbid=Ca/As/An/Bu` (`(Bu=1, Sp=1)`, `Cards I` play, `Assoc I` play, `Sp-1st`, `Ca-1st`, `As-1st`) is **physically forced** into the native `M4` backbone (`card_id`, `set_blocks`, `hex_gnn`, `policy_trunk`, `pol_tail`), transferring **100.0% losslessly** to `FREE` mode!
3. **Why Pre-Upgrade (`upg_cnt == 0`, Turns 0–6) Does NOT Suffer Under `curr_pol = NONE`**:
   - Each individual `forbid(a)` is only `10%` of episodes (`90%` allow card `a`), and each `First-Upg(a)` is only `3%`.
   - Crucially, `V_world(s_t, curr_cond_t)` **subtracts the exact curriculum EV handicap** from every `forbid`/`first_upg` episode, so PPO advantages $A_t = R_t - V_{\text{world}}(s_t, c_t)$ are **strictly zero-centered** across all 11 regimes (no noisy baseline shift pulling Turn 0–5 policy gradients!).
   - Phase 2 then runs `250M` pure `100% FREE` decisions to sharpen Turn 0–6 `ActionDraft`/`SetupKeep` priors with all 5 downstream upgrade basins already fluent.

#### B. Exact 20-Dim Markov-Zeroed Curriculum Vector `curr_cond[B, 20]` (Strictly Value-Only!)
Constructed branchlessly on GPU from the 4 Rust `u8` arrays + **100% public** `scalars` (`upgraded[5]` for actor & opponent):
```python
# Public upgrade counts in {0, 1, 2, 3, 4} from v18 scalars (encode.py:630-632, model_ppo.py:1181)
# _MY_UPG_IDX  = (10, 15, 20, 25, 30)
# _OPP_UPG_IDX = (_W + 10, _W + 15, _W + 20, _W + 25, _W + 30)
upg_cnt_me  = scalars[:, self._my_upg_idx].sum(dim=1, keepdim=True)   # [B, 1]
upg_cnt_opp = scalars[:, self._opp_upg_idx].sum(dim=1, keepdim=True)  # [B, 1]

my_forbid_act  = unpack5(slot_forbid_mask).float() * (upg_cnt_me  < 3.5).float()  # [B, 5]
my_first_act   = unpack5(slot_first_upg).float()   * (upg_cnt_me  < 0.5).float()  # [B, 5]
opp_forbid_act = unpack5(opp_forbid_mask).float()  * (upg_cnt_opp < 3.5).float()  # [B, 5]
opp_first_act  = unpack5(opp_first_upg).float()    * (upg_cnt_opp < 0.5).float()  # [B, 5]
curr_cond = torch.cat([my_forbid_act, my_first_act, opp_forbid_act, opp_first_act], dim=1)  # [B, 20]
```

**5 Mathematical Invariants Satisfied Simultaneously**:
1. **Zero Value Contamination (`V_world` & `V_obs`)**: Distinguishes ALL `11 × 11 = 121` `(my_regime, opp_regime)` pairs cleanly — e.g., `forbid=An` vs `forbid=An` (`V ≈ 0.0`) vs `forbid=An` vs `FREE` (`V ≈ -0.60`), AND keeps `V_obs` (which distills `V_world.detach()` at weight `0.50`) 100% aligned with `V_world` during Phase 1!
2. **Exact `SelfPlay` Zero-Sum Symmetry (`gae.py` Bootstrap Perfection)**: Under seat flip `0 ↔ 1`, `(my_forbid_act, my_first_act) ↔ (opp_forbid_act, opp_first_act)` swaps symmetrically, preserving $V(s, \text{actor}=0, c_{\text{my}}, c_{\text{opp}}) = -V(s, \text{actor}=1, c_{\text{opp}}, c_{\text{my}})$ at every rollout boundary `S_T` (`BootstrapMeta`)!
3. **Exact Markov Expiry → Direct `FREE` Training**:
   - In every `First-Upg(a)` episode, once both seats take their 1st upgrade (`upg_cnt >= 1`, ~85% of the game!), **`curr_cond === 0` identically** — training the exact `FREE` value heads with ZERO bias!
   - In every `Drop-1(a)` episode, once both seats hit `upg_cnt == 4`, **`curr_cond === 0` identically** (since `upgrade_options` can never offer another upgrade per `engine.rs:1344`)!
4. **Exact Bit-Identity `0.000000` at `FREE` & Zero Inference FiLM**:
   - Attach **bias-free, zero-initialized** linear FiLM layers strictly OUTSIDE compiled trunks (matching `_apply_style_film` at `model_ppo.py:1703, 2192, 2383`):
     - `self.curr_film_val = nn.Linear(20, 2 * self.state_dim, bias=False)` (`10,240` params, initialized `weight = 0.0`)
     - `self.curr_film_obs = nn.Linear(20, 2 * self.state_dim, bias=False)` (`10,240` params, initialized `weight = 0.0`, clipped strictly inside `_OBS_ONLY_PREFIXES`!)
     - Applied as `h * (1.0 + gamma) + beta` where `(gamma, beta) = curr_film(curr_cond.to(h.dtype)).chunk(2, dim=-1)`.
   - Because `bias=False`, **`curr_cond == 0` produces `gamma === 0.0, beta === 0.0`, hence `FiLM(h, 0) === h` to exact `0.0` ULP!**
   - Add `"curr_film_"` to `_FRESH_HEAD_EMA_PREFIXES` (`model_ppo.py:2408`) so `ema.ema` warms `curr_film_*` cleanly from update 0 (preventing cold-zero `curr_film` during `aux_inc` TD-bootstrap!).
   - In **Phase 2 (`100% FREE`)**, `curr_cond` is `None` (`=== 0`), `curr_film_*` are frozen (`requires_grad=False`, `0` FLOPs), and on final export `strip_curr_film` removes `curr_film_*` cleanly → **100% vanilla `M4 3B` `v18` checkpoint!**
5. **Strict `v_obs_priv_leak === 0.0`**: `curr_cond` reads ONLY public `scalars` (`upgraded[5]` for both players) + episode curriculum flags (zero hidden deck/hand/finals!), and is `None` at inference!

#### C. `GpuRolloutBuffer` & Collector Plumbing (`buffers.py` + `train_ppo.py`)
- When `has_curriculum=True`, `GpuRolloutBuffer` stores 4 `uint8[max_steps]` tensors (`slot_forbid_mask`, `slot_first_upg`, `opp_forbid_mask`, `opp_first_upg`): **`65,536 × 4 B = 256 KB` VRAM (`0.05%` overhead)**.
- At every rollout step `t`, `collect_rollout` writes the pre-step `(slot_forbid_mask, slot_first_upg, opp_forbid_mask, opp_first_upg)` from `InitialEncodeMeta` / previous `StepMeta.next` alongside `scalars/options/old_logp`.
- **Mandatory `train_ppo.py` Integration Hooks (Zero Drift, Zero Weight-Decay Leak, Zero Bootstrap Mismatch)**:
  1. **Bootstrap & `aux_inc` TD-Bootstrap at `S_T` (`train_ppo.py:748`)**: Pass the `BootstrapMeta` 4-tuple `curr_meta=boot_curr` into **BOTH** `model.forward_value(..., curr_meta=boot_curr)` **AND** `ema.ema.forward_value(..., return_inc_aux=True, curr_meta=boot_curr)` (since `curr_film_val` sits upstream of `aux_inc_world`!).
  2. **Head Attachment & Inactive-Head Freezing (`train_ppo.py:930, 1022`)**: Wire `curr_cond_dim=20` into `attach_track4_heads` (`train_ppo.py:930`, allowing `curr_film_*` in `missing_keys` on `--init-from`) AND into `build_ppo_optimizer` (`train_ppo.py:1022`, explicitly setting `p.requires_grad_(bool(train_curr_film))` and excluding `curr_film_*` from AdamW during Phase 2 `100% FREE` so weight decay NEVER touches unused weights!).
  3. **Opponent Checkpoint Prefix Stripping (`train_ppo.py:1673`)**: Add `"curr_film_"` to `ExternalOpponentManager` / `StratifiedPFSPLeague` ignored-prefix stripping so loading `P1_300M` (or any Phase-1 snapshot) as a frozen opponent in Phase 2 loads cleanly without key-mismatch errors!
- In `ppo_update`, minibatch slicing passes those exact 4 `uint8[mb]` tensors into `model.forward_train(...)` → **guaranteed `ratio == 1.0 ± 1e-6` at update 0** even across episode resets inside `horizon=32`!

---

## 2. Warm-Start Strategy Leveraging Live Stage A2 `E_S` (`ema_350M.pt`)

Live A100 telemetry (`#146`) gives us an extraordinary asset: by ~`16:40`, we will have **`E_S_A2` (`ema_350M.pt`)** — a full `700M`-trained `Sponsors II` specialist already scoring **`52.6%–57.6%` WR vs `M4 3B`** on the 4 pilot maps, with **`pol_frob` only `1.1%` away from `M4 3B`** (`65.79 → 66.53`), plus pre-trained `obs_value_trunk` and 12-target `aux_inc_*` heads!

### Quantitative Comparison of All 3 Warm-Start Options

| Option | Mechanism | Wall-Clock (A100) | Step-0 `Sponsors II` Fluency | Step-0 `Build II` Fluency | Mode-Averaging / Instability Risk | Verdict |
|---|---|---:|---|---|---|---|
| **W1: Direct `M4 3B` + `E_S` Opp Pool** | `--init-from /ema_3000M.pt`, opp=`50% SP + 25% M4 3B + 25% E_S_A2` | `0 min` | **`0.0%` (COLD `-11` logit wall!)** — wastes first `80–120M` re-learning what `E_S_A2` already spent `700M` mastering! | `100%` | Low, but `FREE (35%)` starts `100% Build II` and risks re-fossilizing before `forbid=Bu (10%)` catches up! | Fallback ONLY if Stage A2 fails |
| **W2: Linear Weight Soup (`α·M4 + (1-α)·E_S`)** | Interpolate shared weights `α ∈ {0.50, 0.60, 0.70}` + keep `E_S`'s `obs_*` & `aux_inc_*` | `2 min` sweep on Dev `20261300` | Moderate (if linearly connected) | Moderate | **Non-linear interference risk** on `pol_tail` / `RMSNorm` / `act_build` — MUST NOT be used blind without Dev check! | Fast 2-min pre-screen; adopt ONLY if Dev gate passes |
| **W3 (RECOMMENDED PRIMARY): 12-Min Unbiased Dual-Teacher KL Blend (`M4 3B` + `E_S_A2`)** | `2,000` Greedy games (`~716k` decs = `25s` A100): `1,000g M4 3B` (`500` mir + `500` vs `E_S`) + `1,000g E_S_A2` (`500` mir + `500` vs `M4`) → `3–5` epochs strict `w=1.0` unweighted forward KL + `V_world`/`V_obs` MSE | **`~10–12 min`** | **`~95%+` post-fork (`Sp=1`)!** | **`~98%+` post-fork (`Bu=1`)!** | **ZERO post-fork interference** (`(Bu=1)` & `(Sp=1)` are disjoint in `scalars`!), softens Turn 0–6 `Sponsors II` logit wall to balanced `~40/40/20` opening priors! | **PRIMARY CHOICE** (with 2-min W2 pre-check!) |

### Exact W3 Warm-Start Protocol (`10–12 min`, Zero Hindsight Leakage, Pitfall #11 Safe)
1. **2-Minute W2 Pre-Screen (Optional Free Shortcut)**: Average shared weights `θ_soup(α) = α·θ_{M4} + (1-α)·θ_{E_S}` for `α ∈ {0.50, 0.60}` (copying `obs_*` and `aux_inc_*` from `E_S_A2`). Eval `25` Dev `20261300` deals (4 pilot maps) vs `M4 3B` and vs `E_S_A2`. If `α` ALREADY scores `>= 48%` WR vs BOTH `M4 3B` and `E_S_A2` with `20%–80%` `Sponsors II`, skip straight to Phase 1!
2. **Primary W3 Unbiased KL Blend (`~10 min` on A100)** — otherwise:
   - **Teachers (Exact Checkpoints)**:
     - `T_B = ema_3000M_vobs_dev.pt` (NOT raw `ema_3000M.pt`, which has no `obs_value_trunk`! Ensures `V_obs` has an exact de-privileged `M4 3B` teacher target on all `T_B` rows!).
     - `T_S = E_S_A2/ema_350M.pt` with its **native masked policy `forbid=("build",)`** (`P(Build)=0.0`! NEVER run `E_S_A2` unmasked during W3 collection: during `700M` of Stage A1+A2 `Upgrade(Build)` had `∂logp/∂θ == 0.0`, so unmasking risks OOD `Build II` reversion!).
   - **Data (`< 25s` via `HeadToHeadRunner`, fresh training seeds `>= 20450000`, strictly disjoint from Dev `20261300` & Holdout)**:
     - `1,000` games (`500` `T_B` mirror + `500` `T_B` vs `T_S`) recording `T_B` seats (`~358k` decisions, teacher = `T_B`, `unmasked`).
     - `1,000` games (`500` `T_S` mirror + `500` `T_S` vs `T_B`) recording `T_S` seats (`~358k` decisions, teacher = `T_S`, **native masked `forbid=("build",)`**).
   - **Init**: Start student from `ema_3000M_vobs_dev.pt` + copy `E_S_A2`'s already-warmed `aux_inc_*` weights (so Phase 1 starts with calibrated `V_obs` and `aux_inc` at step 0!).
   - **Loss (Strictly `w = 1.0` Unweighted & Masked-Zero-Safe — ZERO Pitfall #11 Frame Upsampling, ZERO `-1e30` NaN!)**:
     $$\mathcal{L}_{\text{W3}} = \mathbb{E}_{(s, T) \sim \mathcal{D}_{\text{50/50}}} \Big[ \mathrm{KL}_{\text{safe}}\big(\pi_T(\cdot|s) \,\|\, \pi_\theta(\cdot|s)\big) + 0.25\,\|V_{\text{world},\theta}(s) - V_{\text{world},T}(s)\|^2 + 0.25\,\|V_{\text{obs},\theta}(s) - V_{\text{obs},T}(s)\|^2 \Big]$$
     where per-option forward KL is evaluated strictly via `torch.where(pi_T > 0.0, pi_T * (logp_T - logp_student), torch.zeros_like(logp_student))` (so `T_S`'s masked `Upgrade(Build)` with `pi_T == 0.0` contributes exact **`0.0`** with zero `-1e30` NaN, while `T_B`'s 50% share teaches `Build > 0`, yielding clean balanced `~40/40/20` opening priors!).
     - `4` epochs, `mb=2048`, `lr=1.5e-4 → 3.0e-5` cosine, `wd=1e-4`, `bf16` (`~1,400` grad steps = `~8 min` A100!).
   - **Why W3 Beats Binary Stage B1a**: Unlike Stage B1a, W3 needs **ZERO multi-world `ΔEV` oracle labeling** because W3's ONLY goal is a **balanced, dual-fluent warm start** (`Bu=1` + `Sp=1` both fluent, upgrade priors unfrozen at `~40–60%`) — Phase 1 + Phase 2 PPO (`550M` decisions!) then discovers the **true optimal 5-choose-≤4 conditional policy** directly through RL without any Turn-0 binary teacher bottleneck!
3. **Mandatory 2-Minute Post-W3 Sanity Gate (Dev `20261300`, 40 deals = 80g)**:
   - `WR vs M4 3B >= 45%` AND `WR vs E_S_A2 >= 45%` (unmasked, `fail=0, trunc=0`);
   - `act_build` top-1 agreement vs `M4 3B` on `M4 3B` states `>= 95%` (verifying zero Pitfall #11 damage!);
   - Unmasked `Sponsors II` rate `∈ [15%, 85%]` (confirming logit wall broken cleanly without swinging to `100%` extreme!).

---

## 3. Phase 1 → Phase 2 Smooth Annealing Schedule (4-Map Pilot & 10-Map Scale-Up)

### 3.1 Exact Hyperparameter Schedule (Every Pitfall #1–#4 & Tier-1 SOTA Plugin Enforced)

| Parameter | Phase 1a: Full 5-Choose-≤4 Curriculum (`0 → 200M`) | Phase 1b: Smooth Linear Anneal (`200 → 300M`) | Phase 2: Pure `100% FREE` Consolidation (`300 → 550M`) | Pitfall / SOTA Guard |
|---|---|---|---|---|
| **Init** | `--init-from <W3_warm_ckpt>` (fresh `curr_film_{val,obs}` zero-init) | Continuous inside Phase 1 run (zero restart!) | `--init-from <Phase1_ema_300M.pt>` (`curr_film_*` frozen & unused!) | Warm EMA + `obs_warmup=True` covering `curr_film_*` |
| **Curriculum `(FREE / Drop-1 / First-Upg)`** | **`35% / 50% (10%×5) / 15% (3%×5)`** (`curriculum_mirror_sp=False`) | Linear decay every 10 upds (`immediate=False`): `Drop-1: 10%→0%`, `First-Upg: 3%→0%` (`FREE: 35%→100%`) | **`100% FREE`** (`p_drop1=[0;5], p_first_upg=[0;5]`, `curr_cond=None`) | Zero mid-episode discontinuity (`immediate=False`), zero inference FiLM! |
| **Pilot Maps / 10-Map** | `plan3a,plan5a,plan6a,plan8a` *(10-Map Scale: `0→250M` full + `250→400M` anneal)* | Same | Same *(10-Map Scale: `350M` pure `FREE`)* | Pilot `550M` (`~5.1h` A100); 10-Map `750M` (`~6.9h` A100) |
| **Opponent Pool (`--pool-fraction 0.50`)** | `50% SP + 25% M4 3B (unmasked) + 25% E_S_A2 (masked)` (`--fixed-opp-weights 50,50 --compile-opp`) | Same | `50% SP + 25% M4 3B + 25% E_S_A2` *(optional last 100M: `50% SP + 30% M4 3B + 15% E_S_A2 + 5% P1_300M`)* | **Pitfall #3**: `45%–56%` WR sweet spot; beats BOTH `Build II` & `Sponsors II` bosses! |
| **Batch / Epochs** | `2×2048×32 = 131k/upd`, **`mb=2048`**, `ep=1` | Same | Same | **Pitfall #1**: strictly `mb=2048` (NEVER `4096`) |
| **LR & Warmup** | **`8.0e-5 → 3.0e-5`** (cosine across `300M`), `warmup=96` (`~12.6M`) | Continuous cosine tail (`→ 3.0e-5`) | **`4.0e-5 → 1.2e-5`** (cosine across `250M`), `warmup=64` (`~8.4M`) | **Pitfall #4**: conservative fine-tuning LR (`0` Phase-0 shock!) |
| **Entropy & Upgrade Floor** | `ent: 0.0080 → 0.0055`, **`--upgrade-ent-mult 1.5 --upgrade-ent-end 1.0`** (`anneal 200→300M`) | Continuous (`→ 0.0055`, `uem → 1.0`) | `ent: 0.0055 → 0.0040`, `--upgrade-ent-mult 1.2 --upgrade-ent-end 1.0` (`anneal 0→150M`) | Mild upgrade-only exploration (NO `r4` `2.0` + high-LR blowup, NO global `Cards`-spam!) |
| **EMA** | `decay=0.994`, `--ema-init-updates 500`, `obs_warmup=True` | Same | `decay=0.995`, `--ema-init-updates 1000` | Smooth pretrained trunk, fast warm-up on `curr_film_*` |
| **Online `V_obs` & 12-Target `aux_inc`** | `--use-obs-value --obs-val-coef 0.25 --obs-distill-weight 0.50 --obs-val-dropout 0.10` + `--use-inc-aux` (`w_world=0.15, w_obs=0.15, w_pol=0.0`, `aux_boot_weight=0.25` after `2M`) | Same | Same (refines `V_obs` & `aux_inc` purely on `100% FREE` distribution!) | **Pitfall #2**: ZERO reward shaping! Split `obs_only_params` clipping (`#33`) |
| **Tier-1 SOTA Plugins (`#107`)** | `--log-plasticity` (default `True`, uncompiled `ema.ema`, `<2ms`); `--kl-cov-coef 0.0` | Same | `--log-plasticity`; optional **`--kl-cov-coef 0.02 --kl-cov-frac 0.02 --kl-cov-strategic-only`** (guards rare upgrade logits against collapse, 0 `act_build` hits!); `--mmd-coef-start 0.0` default (enable `0.015→0.0` vs `P1_300M` ONLY if a collapse check triggers!) | Already `#107 [TIER1-PLUGINS-APPROVED]` & unit-tested! |
| **Compile / Throughput** | `--fused-adam --compile-set-blocks --compile-hex-gnn --compile-trunks --compile-score-opts --compile-opp --pack-len-align 16` | Same | Same | Track #2 verified **`~30–32k L_dec/s` (`~108–115M dec/h`)** on shared A100 (`<= 4.5 GiB` VRAM)! |

### 3.2 Sample Coverage Verification (Phase 1a `200M` Learner Decisions)
At `~180` learner decisions/seat (`358 dec/game ÷ 2`), Phase 1a (`200M`) generates **`~1.11M` full learner seats**:
- **`FREE`**: `35%` = `70M` decs (`~389k` seats) — continuous real-time integration of all unlocked basins!
- **Each Drop-1 subset (`An/Bu/Ca/As/Sp`)**: `10%` = `20M` decs (`~111k` seats) — **`(Bu+Sp)` co-existence (`forbid ∈ {Ca, As, An}`) gets `60M` decs (`~333k` seats)**!
- **Each First-Upgrade order (`An/Bu/Ca/As/Sp`)**: `3%` = `6M` decs (`~33k` seats) — ample coverage to shatter cold-order myopia (`Ca-1st`, `As-1st`, `Sp-1st`)!

### 3.3 Post-Phase-2 Synergy with `#150` (`force_expand_all_upgrades` + Optional Phase 3 Upgrade ExIt)
Because Phase 2 exports a **100% vanilla `M4` `v18` checkpoint** (`curr_film_*` stripped), it plugs directly into `#150 §2–§3`:
1. Evaluate `M4-Free5 (ema_250M)` on Dev `20261300` (4 pilot maps, 100 deals = 200g) in BOTH **0-sim Greedy** and **`MacroSearch v4.2/v4.3` (`Gen4_Titan`, standard AND `--force-expand-all-upgrades`)** against `M4 3B`.
2. **Conditional Phase 3 — Upgrade-Frame-Only Unbiased ExIt (`#150 §3`, `~1.0h` A100)**:
   - **Harmonized Trigger (`#150 §4.2` & `#152`)**: ONLY if `M4-Free5 + force_expand_all_upgrades` beats `M4-Free5 (standard search)` by **`>= +1.0 VP` on 50 Dev deals (`100g`)** (or **`>= +0.8 VP` on 100 Dev deals `200g`**) — proving 16-ply search finds extra real-time 5-choose-≤4 switching upside beyond `M4-Free5`'s 0-sim upgrade head!
   - Collect `12k–16k` unbiased equal-`K=32` Upgrade Q-vectors + `25k` uniform non-upgrade anchor states (`40–60 min` A100), distill strictly on `Frame::Upgrade` / `UpgradeOrWorker` (`w=1.0`, non-upgrade `MMD k3 / KL` anchor, `act_build` agree `>= 99%`, `0` `V_world`/`V_obs` drift!).

---

## 4. Pure Playing-Strength Gates, Diagnostic Telemetry & 14-Dead-End Audit

### 4.1 Pure Playing-Strength Go/No-Go Gates (ZERO Hardcoded Upgrade-Rate Pass/Fail!)

> **Iron Law**: Playing strength (`paired VP ± SE`, `WR [95% CI]`, `p < 0.05`, `fail=0, trunc=0`, `v_obs_priv_leak == 0.0`) is the **SOLE** Pass/Fail criterion. We NEVER force or fail a checkpoint on arbitrary target upgrade percentages — if optimal play uses `Sponsors II` `18%` on `map0` and `62%` on `plan8a` or `(Bu+Sp)` `14%`, pure WR/VP governs!

| Gate | Benchmark & Seeds | Pass (GO) Criterion | Conditional / Fallback | Hard Stop |
|---|---|---|---|---|
| **G-W3 (Post-Warm-Start, `2 min`)** | Dev `20261300`, 40 deals (80g, 4 pilot maps), Greedy | `WR >= 45%` vs `M4 3B` **AND** `>= 45%` vs `E_S_A2`, `act_build` agree `>= 95%`, `up_sponsors ∈ [15%, 85%]` | Tune W3 epochs (`3→5`) or LR (`1e-4`) | Abort before Phase 1 if `act_build` drops `< 93%` |
| **G-Pilot (4-Map `M4-Free5` Exit)** | Dev `20261300`, **100 deals (`200g`, 4 pilot maps)** vs `M4 3B` (0-sim Greedy + `MacroSearch` equal budget, `v_obs_priv_leak == 0.0`) | **0-sim Greedy `>= +1.0 VP` (`p < 0.05`, no map `< -2.0 VP`) AND `MacroSearch >= +0.5 VP`** → **SCALE TO 10-MAP!** | `+0.3 ≤ Greedy < +1.0 VP` OR `force_expand_all_upgrades` adds `>= +1.0 VP` (50d) / `>= +0.8 VP` (100d) → run `1h` Phase 3 Upgrade ExIt (`#150 §3`) and re-test Dev! | **`< 0.0 VP` in BOTH Greedy & `MacroSearch`** → STOP 10-map scale-up; fall back to `B2 M4-Cond` if Stage A2 Oracle Gate passed! |
| **G-Holdout (10-Map Final, One-Shot!)** | **Blind Holdout `20261209` (`200g`) + `20262000` (`400g`)** vs frozen `M4 3B` (10-map mirror, `fail=0, trunc=0`) | Statistically significant `+VP` (`p < 0.05`) and `WR > 50%` in **BOTH 0-sim Greedy AND `MacroSearch` (`Gen4_Titan`, equal wall-clock/NN budget, `v_obs_priv_leak == 0.0`)** | Report honest numbers (NEVER tune on Holdout!) | Reject checkpoint if regressive |

### 4.2 Mandatory Diagnostic Telemetry (Strictly Non-Gating, Logged on `FREE` Seats Only!)
Powered by unified **`AuditSeatStats.first_upg_taken: u8`** (`255`=none, `0..4`=first `ActionKind`, mirroring `first_upg_turn` at `macro_search.rs:2364`, exposed cleanly across BOTH `ppo_bindings.rs` and `search_bindings.rs`) plus `PpoAuditGame.{seat_forbid_mask, seat_first_upg}` (`#150 §1.2`) and extended `eval_ladder.py`:
1. **All 5 Marginal Upgrade Rates**: `up_animals`, `up_build`, `up_cards`, `up_association`, `up_sponsors` (overall & per-map).
2. **All 5 Drop-1 Subset Rates**: `drop_sp (An+Bu+Ca+As)`, `drop_bu (An+Ca+As+Sp)`, `drop_ca (An+Bu+As+Sp)`, `drop_as (An+Bu+Ca+Sp)`, `drop_an (Bu+Ca+As+Sp)`.
3. **`(Bu + Sp)` Co-Occurrence Rate**: fraction of seats finishing with `(upgrades_mask & 0x12) == 0x12` (broken down by `drop_ca / drop_as / drop_an / <=3-upg`).
4. **All 5 First-Upgrade Order Rates**: `first_an`, `first_bu`, `first_ca`, `first_as`, `first_sp` (and `first_none`).
5. **`≤3`-Upgrade Fast-Finish Rate**: fraction of seats finishing with `upgrades_mask.count_ones() <= 3` (with mean `avg_turns` & `avg_vp` conditioned on `upg_cnt <= 3` vs `== 4`).
6. **Per-Curriculum Slice WR & EV Diagnostics (Phase 1 only)**: `WR_vs_opp`, `ev_win`, `pol_frob`, `pol_spec_ratio`, `silu_neg_tail_frac`, and `FREE`-only upgrade entropy logged every 10 updates to `metrics.jsonl`.

### 4.3 Complete 14-Dead-End & Red-Team Verification Matrix

| Risk / Dead-End | Exact `M4-Free5` Structural Protection |
|---|---|
| **Pitfall #1 (`mb=4096`)** | Strictly `minibatch_size=2048` across W3, Phase 1, and Phase 2. |
| **Pitfall #2 (Reward shaping)** | ZERO reward shaping! Canonical 12-target `aux_inc_{world,obs}` (`w=0.15`, `aux_inc_pol=0.0`) strictly self-supervised. |
| **Pitfall #3 (`<32%` WR stomp / crush)** | W3 starts `>=45%` vs both `M4 3B` & `E_S_A2`; `50% SP + 25% M4 3B + 25% E_S_A2` keeps `VsOpp` WR in `45%–56%`; live `<32%` circuit breaker active. |
| **Pitfall #4 (Phase 0 shock / cold EMA)** | Conservative LR (`8e-5→3e-5` P1, `4e-5→1.2e-5` P2), long warmup (`96/64`), warm EMA (`500/1000`) + `obs_warmup=True` on `curr_film_*` & `aux_inc_*`. |
| **Pitfall #5 (`vobs` leakage)** | `curr_cond` uses ONLY public `scalars` (`upgraded[5]`) + curriculum bits, `curr_film_obs` clipped inside `_OBS_ONLY_PREFIXES`, `curr_cond=None` at inference (`v_obs_priv_leak === 0.0`). |
| **Pitfalls #6–#8 (`v18` / `GameState` / Oracle)** | Zero `GameState` or `v18` changes; `PpoSlot::mix_u64` never touches `GameState.rng`; final exported checkpoint is 100% vanilla `M4` `v18` (`curr_film_*` stripped). |
| **Sprint 4A (Single-node forcing collapse)** | Full-episode stochastic curriculum (`60M` decs of `Bu+Sp`!) + W3 dual-fluent warm start builds full Turn 0–33 co-adaptation BEFORE `FREE` consolidation. |
| **Sprint 4B (4×–8× upsampling breaks `act_build`)** | Strict `w=1.0` unweighted forward KL in W3 (verified `act_build >= 95%`); optional Phase 3 ExIt distills ONLY Upgrade frames with non-upgrade `MMD k3 / KL` anchor (`act_build >= 99%`). |
| **`r4` Extreme Swing (`100% Bu → 100% Sp`)** | Symmetric 5-way Drop-1 + 5-way First-Upg + `35%→100% FREE` + balanced `{M4 3B, E_S_A2}` opponents + optional strategic `KL-Cov` prevents swinging to ANY single extreme. |
| **Value Contamination (`#149` #2)** | Exact 20-dim Markov-zeroed `curr_cond` (`my` + `opp`) passed to BOTH `curr_film_val` & `curr_film_obs` across `Initial`, `Step.next`, AND `BootstrapMeta` (`S_T`), zeroing to exact `0.0` at `FREE` and post-expiry! |

---

## 5. Implementation Scope & Compute Budget (A100 & Dedicated L4)

### Minimal Clean Python Additions (Strictly Inside `track3_4_ppo/` & `track4_multi/`, Zero Staged Edits Until `[M4-FREE5-SPEC-APPROVED]`)
1. `track3_4_ppo/files/python/ppo/model_ppo.py` (~95 LOC):
   - Per-row `row_forbid_mask` & `row_first_upg` dual-side masking in `_score_options_common` + `_score_options_train_core` (with `n_upg_per_row == 5` bijection, `first_upg_mask_worker=True`, dedicated `_score_options_*_curr` compiled path when active).
   - Optional `curr_cond_dim: int = 0` (`20` when active): bias-free zero-init `curr_film_val` & `curr_film_obs`, `_build_curr_cond(scalars, slot_forbid, slot_first, opp_forbid, opp_first)`, `"curr_film_"` in `_FRESH_HEAD_EMA_PREFIXES` & `_OBS_ONLY_PREFIXES` (`curr_film_obs`), and `strip_curr_film()` export helper.
2. `track3_4_ppo/files/python/ppo/buffers.py` (~25 LOC): optional 4 `uint8[max_steps]` curriculum arrays in `GpuRolloutBuffer` (`256 KB` VRAM, `None` when disabled).
3. `track3_4_ppo/files/python/ppo/train_ppo.py` (~100 LOC): CLI flags (`--curr-p-drop1`, `--curr-p-first-upg`, `--curr-anneal-start-m`, `--curr-anneal-end-m`, `--curr-mirror-sp`, `--first-upg-mask-worker`, `--strip-curr-film-on-save`), `attach_track4_heads` (`line 930`) + `build_ppo_optimizer` inactive `curr_film_*` freezing (`line 1022`), `ExternalOpponentManager` `"curr_film_"` strip prefix (`line 1673`), live `set_upgrade_curriculum(..., immediate=False)` scheduler every 10 upds, `BootstrapMeta` `curr_meta` pass-through to BOTH `model.forward_value` and `ema.ema.forward_value(..., return_inc_aux=True)` (`line 748`), and `FREE`-only 5-subset / 5-order / `(Bu+Sp)` / `<=3`-upg audit summary.
4. `track4_multi/warmstart_free5.py` (~220 LOC NEW): 2-min W2 soup pre-screen + 10-min W3 unbiased dual-teacher (`ema_3000M_vobs_dev.pt` + native masked `E_S_A2` via masked-safe `torch.where(pi_T > 0, ...)` `w=1.0` KL blend) + mandatory Dev `20261300` sanity gate.
5. `track3_4_ppo/files/python/ppo/eval_ladder.py` (~35 LOC): read unified `AuditSeatStats.first_upg_taken` (`0..4` / `255`) and emit 5-subset, 5-first-upgrade, `(Bu+Sp)`, and `<=3`-upg diagnostic fields in `audit_phase0` / `by_map[m]["audit"]` across BOTH `HeadToHeadRunner` and `MacroH2HRunner`.

### Mandatory Unit Tests Before Launch (`Gate U-Free5`, `< 2 min` CPU+CUDA)
1. **Per-Row Dual-Side Mask Parity**: Mixed batch of `FREE`, all 5 `Drop-1(a)`, and all 5 `First-Upg(a)` rows (covering `Frame::Upgrade` and `Frame::UpgradeOrWorker` at `upg_cnt ∈ {0, 1, 2, 3, 4}`): `0` masked picks, `n_unmasked >= 1` everywhere, exact `ratio == 1.0 ± 1e-6` at update 0, finite `bf16`+`fp32` grads, `∂logp/∂θ == 0.0` on forced 1-option `First-Upg` frames, and `0` `Worker` evasion picks at `upg_cnt == 0`.
2. **Exact-Markov `curr_cond` & Zero-Leakage**: Verify `curr_cond == 0.0` identically on `FREE`, on `First-Upg` with `upg_cnt >= 1`, and on `Drop-1` with `upg_cnt == 4`; verify `max|V(curr=0) - V(strip_curr_film)| == 0.0`; verify `v_obs_priv_leak == 0.0`; verify `BootstrapMeta` passes non-zero `curr_cond` on unfinished masked slots across episode resets inside `horizon=32`.

### End-to-End Wall-Clock Budget (Verified Shared A100 `~30–32k L_dec/s` vs Dedicated L4 `~2.0×`)

| Stage | Decisions / Games | Shared A100 (`<=6T`) | Dedicated L4 (`24 GiB`) | Gate |
|---|---|---:|---:|---|
| **0. Warm-Start (`W2` screen + `W3` KL blend)** | `2,000g` (`716k` decs) + `4` ep + `40`-deal Dev gate | **`0.25h`** (`15m`) | `0.5h` | `G-W3`: `>=45%` vs both `M4 3B` & `E_S_A2`, `act_build >= 95%` |
| **1. 4-Map Pilot Phase 1 (`0→200M` full + `200→300M` anneal)** | `300M` (`pool=0.50`, `30–32k L_dec/s`) | **`2.7h`** | `5.4h` | Live `FREE` diversity + `VsOpp WR >= 42%` + plasticity clean |
| **2. 4-Map Pilot Phase 2 (`100% FREE` polish)** | `250M` (`pool=0.50`, `30–32k L_dec/s`) | **`2.2h`** | `4.4h` | Strip `curr_film_*` → vanilla `M4` `v18` ckpt |
| **3. 4-Map Dev `20261300` Gate** | `100` deals Greedy (`3m`) + `MacroSearch` (`50`–`100` deals, CUDA Graph ON) | **`1.4–2.6h`** | `2.8–5.0h` | **`G-Pilot`**: Greedy `>= +1.0 VP (p<0.05)` & Search `>= +0.5 VP` *(Pilot Subtotal: **`6.5–7.8h` A100** / `13.1–15.3h` L4!)* |
| **4. Optional Phase 3 Upgrade ExIt (`#150 §3`)** | `12k–16k` `K=32` Upgrade Q-vectors + `w=1.0` distill | **`1.0h`** | `2.0h` | Trigger ONLY if `force_expand_all_upgrades` adds `>= +1.0 VP` (50d) / `>= +0.8 VP` (100d) |
| **5. 10-Map Scale-Up (if `G-Pilot` PASS)** | Warm-start from 4-map `M4-Free5`: `400M` P1 + `350M` P2 | **`6.8h`** | `13.5h` | Dev `20261300` 10-map check (`+VP`, no map `< -2.0 VP`) |
| **6. One-Shot Blind Holdout Gate** | `20261209` (`200g`) + `20262000` (`400g`), Greedy + `MacroSearch` | `2.6h` (+`5.2h`) | `5.2h` (+`10.0h`) | Pure WR/VP superiority (`p < 0.05`, `fail=0, trunc=0`) |
