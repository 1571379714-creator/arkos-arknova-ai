# Track #4 Technical Specification: 2-Stage Multi-Archetype Unlock (`M4-SponII` → Hard Oracle Gate → Conditional `M4-Flex` / `M4-Cond`)

> **Status**: Design Spec (Ready for Red-Team Audit; strictly zero GPU / zero repo edits)  
> **Owner**: `train-arch-audit`  
> **Base Checkpoint**: `M4 3B` (`r2_m4_10map_3b/ema_3000M.pt`, 10.9M params, `v18`, scalar MSE, `sha256=1788a797c32c`)  
> **Built Strictly On**: Track #1 (`MacroSearch v4.2` packed `22.9 s/g` / `125.2 ms/dec`, 90/90 Oracle `0.0` diff, `#49–#51`) + Track #2 (`36,273.5 dec/s` = **`130.6M dec/h`** pure self-play, `~31.7k L_dec/s` = **`114.1M dec/h`** at `pool_fraction=0.50`, split `obs_*` grad-clipping, warm EMA, online `V_obs`, `#34/#38`)  
> **Companion Docs**: `TRACK3_VRANK_M4_SPEC.md` (shared `BreakResolved` realized-income target ABI) · `TRACK3_4_EXECUTION_PLAN.md` (`#57`, verified `M4` ladder inventory & multi-day A100 schedule)

---

## 0. Forensic Motivation & Empirical Baseline

### 0.1 Empirical `M4 3B` Multi-Map Fossilization Telemetry (`#20`, 1,000 seats, `fail=0, trunc=0`)
Live A100 telemetry (`50 deals/map × 10 maps = 500g`, Dev `20261300+`) proves `M4 3B` is **100% fossilized in a single upgrade archetype** despite 3B decisions across 10 diverse maps:

| Metric | Overall 10-Map (`1,000` seats) | Highest-Prior Pilot Maps (`plan3a / plan5a / plan6a / plan8a`) |
| :--- | :--- | :--- |
| **Upgrade Rates (`An/Bu/Ca/As/Sp`)** | `100.0% / 100.0% / 100.0% / 99.6% / 0.0%` (`0 / 3,996` legal `Sponsors II` picks!) | `0.0%` Sponsors II on EVERY map (including `plan8a` at `6.1` sponsors/game!) |
| **1st Upgrade Order (`Bu / An / Ca`)** | `80.4% / 19.3% / 0.3%` | **`plan8a`**: `33%` An-1st / `67%` Bu-1st; **`plan7a`**: `30%` An-1st; **`plan5a`**: `27%` An-1st; **`plan3a`**: `20%` An-1st |
| **2-Shield Worker (`W2@1w`)** | **`0.0%` (`0 / 279` frames at `workers == 1`)** | **`plan2a`**: `60` opps, **`plan6a`**: `40` opps, `plan3a/4a`: `34`, `plan1a`: `33`, `plan5a`: `32` |
| **Map VP / Sponsors Played** | `13.69 VP`, `5.27` sponsors/g, `32.96` turns | **`plan6a`**: lowest `11.0 VP` (`40` W2 opps); **`plan3a`**: `11.4 VP` (`5.5` sp/g); **`plan5a`**: `14.9 VP` (`5.6` sp/g); **`plan8a`**: `15.4 VP` (`6.1` sp/g) |
| **Upgrade Combos** | `996/1000` `An+Bu+Ca+As`, `4/1000` `An+Bu+Ca` | Zero diversity even when `MacroSearch v4.1 Gen4_Titan` (`#49`) runs (`up_sponsors = 0.0%`) |

### 0.2 Why Both Historical Attempts Failed (and How Track #4 Avoids Both Traps)
1. **Why `r4_m3v3_spon2_unlock` (`0 → 300M`, `map0`, `spon2_force_prob=0.25, uem=2.0, lr=6.5e-4`) proved viability yet failed to beat `286M`**:
   - Verified in `r4_m3v3_spon2_unlock/metrics.jsonl`: by `24.8M`, `up_sponsors` jumped from `0% → 99.8%` (`free_rate=68.6%`), reaching `100.0%` at `100M` and staying locked at `99.9%` (`free_rate=75.9%`) through `300M` (`-1.24 VP` vs `286M`).
   - **Root cause**: `r4` proved a co-adapted `Sponsors II` basin is genuinely competitive, **but** forcing one PPO policy into `Sponsors II` caused all card-keep / enclosure / tempo weights to co-adapt exclusively to `Sponsors II`, extinguishing `Build II` (`100% Bu -> 100% Sp`, swapping one rigid extreme for another!).
2. **Why Sprint 4A (`map0 3B` single-node forcing, `43.65M`) collapsed completely**:
   - On a converged `Build II` `3B` policy, forcing `Sponsors II` or `W2@1w` at a single decision node yielded true returns (`-0.858 / -0.627`) *worse* than `BASE V_world` (`-0.598 / -0.166`), and unmasking instantly snapped back to `0%`, because the downstream Turn 1–33 policy had zero `Sponsors II` co-adaptation.
3. **Track #4 Core Thesis — Decouple Basin Mastery (Stage A) from Conditional Routing (Stage B) with a Hard Statistical Gate Between Them**:
   - **Stage A**: Train a dedicated, fully co-adapted **`M4-SponII` Specialist (`E_S`)** from `M4 3B` via a **strictly dual-side consistent `('upgrade', 'build')` mask** + **3-trunk realized recurring-income/potential auxiliary heads** (ZERO reward shaping!) + **mirror-first → calibrated `M4` ladder** (`40%–50%` WR sweet spot).
   - **Hard Dev `20261300` Oracle Gate**: Measure **leak-free split-determinization portfolio gain** of `{E_B, E_S}` vs `E_B` (`M4 3B`) alone (`>= +1.5 VP` hard Go gate; zero Stage B compute wasted if `E_S` cannot add real conditional VP!).
   - **Stage B**: Unify the two already-mastered specialists (`E_B` and `E_S`) via **anti-hindsight-leakage multi-world `ΔEV` trajectory distillation** covering BOTH pre-fork (`Turn 0 → Build II / Sponsors II picked`, including the 19.3–33% Animals-first games!) AND post-fork (`Build II == 1` vs `Sponsors II == 1` full-game execution), racing **Option B2 (`M4-Cond` 1-bit Style FiLM + Dual-Archetype Search)** vs **Option B1 (`M4-Flex` single unconditioned net + zero-forcing free PPO)**.

---

## 1. Stage A: `M4-SponII` Specialist (`E_S`) Engineering Specification

### 1.1 Dual-Side Consistent Upgrade Mask (`forbid_upgrade_actions=("build",)`)

#### A. Exact Rust Engine Legal-Action Verification (`arknova-core`)
Exhaustive scan of `crates/arknova-core/src/` confirms **exact 2 frames** ever emit `ActionKey::Upgrade(a)`:
1. `Frame::Upgrade { player }` (`engine.rs:975`) → `upgrade_options(state, *player)` (`engine.rs:1329-1345`).
2. `Frame::UpgradeOrWorker { player }` (`engine.rs:976-983`) → `upgrade_options(state, *player)` plus `ActionKey::Worker` when `player.workers < T::MAX_WORKERS`.

**Exact Option Encoding (`crates/arknova-encode/src/v17.rs:807-810`)**:
Every `ActionKey::Upgrade(a)` in BOTH frames encodes identically as `option_words[:, 0] == WORD_UPGRADE_ID` (`"upgrade"`) and `option_words[:, 1] == action_kind_word_id(a)` (`"build"` for `ActionKind::Build`).

**Mathematical Non-Emptiness Proof (`engine.rs:1331-1344`)**:
```rust
if player.upgrade_count() >= 4 { return vec![ActionKey::Skip]; }
let opts: Vec<ActionKey> = ActionKind::ALL.iter().copied()
    .filter(|&a| !player.is_upgraded(a)).map(ActionKey::Upgrade).collect();
```
Since `|ActionKind::ALL| == 5`, whenever `ActionKey::Upgrade(ActionKind::Build)` is offered, `player.upgrade_count() <= 3`, which guarantees **at least `5 - 3 = 2` un-upgraded action cards** exist (`Build` + at least `1` other card). Thus masking `('upgrade', 'build')` **always leaves `>= 1` legal upgrade option** in `Frame::Upgrade` (and `>= 1` upgrade + optional `Worker` in `Frame::UpgradeOrWorker`).

#### B. Exact PyTorch Dual-Side Implementation (`model_ppo.py` — Single Compiled Codepath)
In `FastArkNovaPPONet`:
- Add optional constructor/config field **`forbid_upgrade_actions: tuple[str, ...] = ()`** (default `()`, omitted from `self.cfg` when empty so existing `/ema_3000M.pt` checkpoints load bit-identical with `frozen_drift == 0.0`).
- Precompute static buffer `_forbid_upg_word_ids: Tensor` (1D `int64` tensor of forbidden `word_id`s, e.g. `[encode.WORD_INDEX["build"]]`) plus helper `set_forbid_upgrade_actions(actions: tuple[str, ...])` (rebuilds buffer and clears `_compiled_cache` cleanly).
- **Single-source masking inside `_score_options_common` (`model_ppo.py:1330-1453`)** — shared identically by `forward_act` (`old_logp`) AND `forward_train` (`new_logp`):
  1. Compute option mask (strictly zero-cost no-op when `_forbid_upg_word_ids.numel() == 0`):
     ```python
     # Both Frame::Upgrade & Frame::UpgradeOrWorker encode ActionKey::Upgrade(a) as (WORD_UPGRADE, WORD_a)
     is_upg_opt = ow[:, 0] == self._word_upgrade_id
     is_forbid_w1 = (ow[:, 1].unsqueeze(1) == self._forbid_upg_word_ids.unsqueeze(0)).any(dim=1)
     forbid_mask = is_upg_opt & is_forbid_w1
     # Branchless defensive GPU guard: NEVER mask all options of any decision row (even in synthetic tests!)
     n_unmasked = torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
         0, owner, (~forbid_mask).to(torch.int32)
     )
     forbid_mask = forbid_mask & (n_unmasked.index_select(0, owner) > 0)
     ```
  2. Apply **BEFORE `log_probabilities`** (`model_ppo.py:1420`):
     - Notice every option in `Frame::Upgrade` and `Frame::UpgradeOrWorker` maps to `cat == 6` (`is_build_dec == False`, `cat_logp[:, 6] == 0.0`).
     - Set `raw_logits_eff = raw_logits.masked_fill(forbid_mask, -1e30)` and pass `raw_logits_eff` into `log_probabilities(raw_logits_eff, group_id, b * 7)`.
     - Because `-1e30` is finite (not `-inf`), `shifted.exp() == 0.0` strictly on masked options; `total` normalizes strictly over the remaining unmasked legal options (`sum_{j legal} exp(logp[j]) == 1.0`, `exp(logp[masked]) == 0.0`), and `masked_fill` zeroes the backward gradient to `raw_logits[masked]` identically!
  3. **CRITICAL `NaN` / Explosion Guard in `_score_options_train_core` (`model_ppo.py:1546-1554`)**:
     - If raw `-1e30` leaked into `r_shift` / `z_raw`, `r_shift * r_shift` would overflow to `+inf`/`NaN`!
     - Therefore `_score_options_common` returns `valid_opt = ~forbid_mask` (bool `[M]`), and `_score_options_train_core` uses `raw_logits` (unmasked, finite!) multiplied by `valid_opt.float()`:
       ```python
       v_f = valid_opt.float()
       v_cnt_raw = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(0, owner, v_f)
       v_cnt = v_cnt_raw.clamp_min(1.0)
       # Detached mean over valid options only -> exact shift-invariance + finite grads!
       r_mean_det = (raw_logits.detach() * v_f).sum() / v_f.sum().clamp_min(1.0)
       r_shift = torch.where(valid_opt, raw_logits - r_mean_det, torch.zeros_like(raw_logits))
       neg_plogp = torch.where(valid_opt, -logp.exp() * logp, torch.zeros_like(logp))
       ent_r_r2 = torch.stack((neg_plogp, r_shift, r_shift * r_shift), dim=1)
       agg = torch.zeros((b, 3), device=state.device, dtype=torch.float32).index_add(0, owner, ent_r_r2)
       ent_flat = agg[:, 0]
       raw_mean = agg[:, 1] / v_cnt
       z_raw = (0.5 * (agg[:, 2] / v_cnt - raw_mean * raw_mean).clamp_min(0.0)) * (v_cnt_raw >= 2.0).float()
       ```
     - Also `sample_gumbel_max` (`model_ppo.py:639-655`): masked options have `logp <= -1e30`, while legal options have `logp > -50` and Gumbel noise `∈ [-3.3, +13.8]` → probability of picking a masked option is strictly `0.0` (both `greedy=False` and `greedy=True`).
  4. **CRITICAL Opponent-Isolation Bug Guard (`train_ppo.py:1861-1872, 1326-1336`)**:
     - In existing `train_ppo.py:1861`, `opp_net = copy.deepcopy(ema.ema)` would accidentally copy the learner's `forbid_upgrade_actions=("build",)` onto frozen `M4 1B/2B/3B` opponents in Stage A2!
     - **Mandatory fix**: `ExternalOpponentManager.__init__` records `self.forbid_lists[idx] = tuple(ckpt["cfg"].get("forbid_upgrade_actions", ()))`, and `_load_idx` calls `net.set_forbid_upgrade_actions(self.forbid_lists[idx])` after loading weights. Thus frozen `M4` bosses ALWAYS play full unmasked `Build II` during Stage A2 training AND ladder eval (`train_ppo.py:2361`), while `E_S` plays masked!
  5. **Keep `has_slot` (`model_ppo.py:1396`) unchanged** during `--init-from /ema_3000M.pt` warm-start so initial upgrade logits have zero step-0 shock.

#### C. Mandatory Unit-Test & Update-0 Gate (`test_dual_mask_ratio`)
Before launching Stage A1, an automated CPU+CUDA unit test MUST assert:
1. Across 2,000 real `Frame::Upgrade` + `Frame::UpgradeOrWorker` batches from `PpoVecEnv`: `0` sampled picks of `('upgrade', 'build')` (`P == 0.0`), `n_unmasked >= 1` on 100% of rows, and `sum_legal exp(logp) == 1.0 ± 1e-5`.
2. **Exact PPO Update-0 Ratio Parity & Finite Grads (`bf16` + `fp32`)**: before the first `optimizer.step()`, `max |logp_train - logp_act| == 0.0`, `ratio = exp(new_logp - old_logp) ∈ [1.0 - 1e-6, 1.0 + 1e-6]`, `approx_kl < 1e-10`, and under **BOTH `torch.autocast("cuda", dtype=torch.bfloat16)` AND `fp32`**, `entropy` / `logit_z_loss` / **`all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)`** strictly hold (with `grad == 0` on masked logits).
3. Frozen `ExternalOpponentManager` loading `/ema_3000M.pt` inside a masked learner run retains `opp_net.forbid_upgrade_actions == ()` and picks `Build II` normally.

---

### 1.2 Realized Recurring-Income & Development-Potential Auxiliary Heads (ZERO Reward Shaping!)

> **Pitfall #2 Red Line**: These targets **NEVER** enter `adv`, `ret_win`, `ret_mgn`, or GAE reward. They are **100% self-supervised auxiliary prediction heads** shaping trunk representations using unbiased realized episode-suffix ground truth!

#### A. Unified Canonical 12-Target Schema (100% Locked Identically Across Track #3 `Vrank-M4` & Track #4!)
For any decision state $s_t$ with acting seat `me` and opponent `op = 1 - me`, define the **exact 12 canonical realized future quantities** over the post-$s_t$ episode suffix until `state.over == true` (automatically **`0.0` after the final break**; exact seat-swap symmetry `(0↔1), (2↔3), (4), (5), (6↔7), (8↔9), (10↔11)` for `gae.py`, linearly spanning every `diff` target in Track #3!):

| Idx | Target Name | Exact Realized Definition (Perspective of `me`) | Divisor | Bellman / Horizon Coverage |
|---:|---|---|---:|---|
| 0, 1 | `next_break_inc_{me,op}` | Realized money gained by `{me,op}` across **entire Phase 2 of the immediately next resolved Break** (Appeal + Kiosk + Map + Tokens + **ALL Sponsor break incomes**; `0` if no more breaks occur) | `/ 25.0` | **Exact unbootstrapped MC on ~55–65% of `horizon=32` early/midgame steps** (breaks recur every ~25–30 learner decs!), TD-bootstrapped on remaining ~35–45% |
| 2, 3 | `rem_total_inc_{me,op}` | Sum of realized Break Phase-2 money over **all remaining breaks** from $s_t$ to `state.over` (`0` after final break) | `/ 75.0` | Exact additive Bellman: $R(t) = b_{\text{inc}}(t) + \mathbf{1}[\text{alive}] R(t+1)$ |
| 4 | `rem_breaks` | Count of remaining Break resolutions from $s_t$ to `state.over` (`0` after final break) | `/ 4.0` | Exact additive Bellman: $R(t) = b_{\text{evt}}(t) + \mathbf{1}[\text{alive}] R(t+1)$ |
| 5 | `rem_turns` | Remaining combined player turns `final_total_turns - cur_total_turns` from $s_t$ to `state.over` | `/ 40.0` | Exact telescoping turns (same as `gae.py:303-305`): `(final_t - cur_t)/40`, TD-bootstrapped `(boot_t - cur_t)/40 + boot_rem_t` |
| 6, 7 | `fut_appeal_delta_{me,op}` | `final_appeal[seat] - cur_appeal_at_t[seat]` | `/ 45.0` | Exact telescoping delta: $\Delta a(t) + \mathbf{1}[\text{alive}] R(t+1)$ |
| 8, 9 | `fut_cons_delta_{me,op}` | `final_cons[seat] - cur_cons_at_t[seat]` | `/ 18.0` | Exact telescoping delta: $\Delta c(t) + \mathbf{1}[\text{alive}] R(t+1)$ |
| 10, 11 | `fut_vp_delta_{me,op}` | `final_vp_with_final_scoring[seat] - cur_vp_at_t[seat]` | `/ 50.0` | Exact telescoping delta: $\Delta \text{vp}(t) + \mathbf{1}[\text{alive}] R(t+1)$ |

#### B. Exact Rust Extraction & Boundary-Safe Bellman TD-Bootstrap (Zero `GameState` / `v18` Changes)
Why we CANNOT approximate break income as `money_after_step - money_before_step` or `appeal_income + kiosk_income`:
1. `Sponsors(X)` grants `X` money AND advances `break_pos`, triggering `Frame::Break` inside the **same `engine::step_trusted` call** (`drain_auto`); diffing money across `step_trusted` mixes play cash with Break income!
2. Approximating via `appeal + kiosk` misses **Sponsor break incomes** (`effects.rs:1960`, `BreakIncomeItem::Sponsor(cid)`) — the exact economic engine of `Sponsors II`!

**Zero-Cost Canonical Hook (100% Shared with Track #3 `PostLeafCollector` — Exact `PublicEvent` Reuse!)**:
- Reuse Track #3's exact 2 zero-cost `PublicEvent` variants (`BreakIncomeBegin` at `engine.rs:2206` when `Frame::Break` transitions `phase 1 -> 2`, strictly AFTER `DiscardHand` and any pre-break `Sponsors(X)` cash; and `BreakIncomeEnd` at `engine.rs:2251` on `phase == 3` pop, strictly AFTER all `Appeal + Kiosk + Map + Token + Sponsor` break incomes including multi-decision `TokenBreakOrder`!) — identical `Cell<bool>` fast guard as Track #1 `public_events.rs`, **0 bytes added to `GameState`**, **0 rules/RNG/snapshot/v18 diff**, **90/90 Oracle `0.0` diff preserved!**
  - **Mandatory Reset & Mid-Break Boundary Guards (`P0-T4.2`)**: `EnvSlot` owns `pre_break_money: Option<[i32; 2]>` across ticks; `BreakIncomeBegin` sets `pre_break_money = Some([p0.money, p1.money])` and `BreakIncomeEnd` emits `seat_money_gain = [p0.money - pre[0], p1.money - pre[1]]` and resets `pre_break_money = None`. **`EnvSlot::reset_game` unconditionally clears `self.pre_break_money = None`** on BOTH normal termination and `MAX_DECISIONS` truncation!
- In `crates/arknova-search/src/ppo_env.rs` (`StepMeta` + `FinalAuxTargets` + `BootstrapMeta`):
  - Add per-step compact arrays (ONLY populated when `collect_inc_aux=true`):
    - `step_break_occ: Vec<u8>`, `step_break_inc: Vec<[f32; 2]>`, `step_cur_stats: Vec<[i16; 6]>` (`[ap0, ap1, co0, co1, vp0, vp1]` at $s_t$),
    - `boot_cur_stats: Vec<[i16; 6]>` AND **`boot_in_break_phase2: Vec<u8>`** (`u8::from(slot.pre_break_money.is_some())`) at rollout boundary $S_T$, plus `final_appeal: [i16; 2]` in `FinalAuxTargets`.
- **Exact `horizon=32` Bellman Recursion + Fast-Warmed `ModelEMA` TD-Bootstrap (`gae.py` + `model_ppo.py`)**:
  - **If a Break resolves at step `k`**: `next_break_inc[k]` gets an **EXACT unbootstrapped MC target** (`weight = 1.0`, covering ~55–65% of early/midgame steps directly!); `rem_total_inc` and `rem_breaks` add `b_inc[k]` / `1` and continue backward.
  - **If `done[k] == 1`**: all 3 break targets (`next_break_inc`, `rem_total_inc`, `rem_breaks`) and `rem_turns` reset to `0.0` (exact after final break!), and the 3 delta targets compute exact `final - cur_at_k` (`weight = 1.0`).
  - **At rollout boundary `S_T`** (unfinished episodes): bootstrap remaining suffix using `ema.ema.aux_inc_world(v_state(S_T))` with `aux_boot_weight = 0.25` after `2M` warmup (`0.0` before `2M` warmup; `truncated == 1` strictly masked `weight = 0.0`). **Mid-Break Guard**: whenever `boot_in_break_phase2[s] == 1` (i.e., `S_T` pauses mid-`TokenBreakOrder` inside Break Phase 2!), **mask `next_break_inc` & `rem_total_inc` TD-bootstrap weight to `0.0`** on slot `s`'s unfinished suffix so a half-paid break never double-counts!
  - **Mandatory `ModelEMA` Fast-Warmup Fix (`P0-T4.2`, `model_ppo.py:1892`)**: Extend `_OBS_EMA_PREFIXES` → **`_FRESH_HEAD_EMA_PREFIXES = ("obs_value_trunk", "obs_val_head", "obs_mgn_head", "aux_inc_world", "aux_inc_obs", "aux_inc_pol")`**! Without this fix, `--ema-init-updates 500, decay=0.994` would leave `ema.ema.aux_inc_world` **91.4% frozen at zero init** after `2M` (`1 - 0.994^15 = 8.6%`), poisoning TD-bootstrap targets for 30–50M steps! With `obs_warmup=True` covering `_FRESH_HEAD_EMA_PREFIXES`, `aux_inc_world` warms from update 0 (`d=(1+u)/(10+u)`) and absorbs `>90%` of trained weights cleanly before `2M` bootstrap activation!
  - **Zero-sum / seat-perspective exactness**: precompute `[n_envs, 2, 12]` seat-swapped bootstrap tables (`(0↔1), (2↔3), (4), (5), (6↔7), (8↔9), (10↔11)`) matching `gae.py:165-179`.

#### C. Exact Trunk Attachment & Converged-Policy Gradient Protection (`P1-T4.5`, `model_ppo.py` + `train_ppo.py`)
When `--use-inc-aux` is enabled (`cfg["use_inc_aux"] = True`):
- Attach lightweight 2-layer SiLU MLP heads (`256 -> 128 -> 12`, `~34.4k` params each, final linear layer initialized `×0.05`, bias `0`):
  1. `aux_inc_world(v_state)` on `value_trunk`: Smooth-L1 loss, weight **`0.15`**, clipped in `val_only_params`. *(Note: on `M4 3B`, `r2_m4_10map_3b/config.json:39` has `val_enc_grad_scale == 1.0`, so `aux_inc_world` ALREADY shapes the entire shared encoder `card_id / set_blocks / hex_gnn / input_norm` cleanly!)*
  2. `aux_inc_obs(o_state)` on `obs_value_trunk(inputs.detach())`: Smooth-L1 loss, weight **`0.15`**, **strictly de-privileged (`v_obs_priv_leak == 0.0`)**, clipped strictly inside **`obs_only_params`** (Track #2 `#33` isolation!).
  3. `aux_inc_pol(state)` on `policy_trunk` (**`P1-T4.5` Shock Guard**): **default `--inc-aux-pol-coef 0.0`** in Stage A1 baseline (avoiding uncalibrated supervised grad shock into the converged 3B `256d` action-scoring subspace!). When enabled in a controlled 50M ablation (`--inc-aux-pol-coef 0.05`), **strictly train `aux_inc_pol` on `state.detach()` for the first `2M` decisions (`--inc-aux-pol-detach-m 2.0`)** before un-detaching into `policy_trunk`, logging `gn_aux_pol` independently!
- **Checkpoint compatibility**: `_INC_AUX_PREFIXES = ("aux_inc_world", "aux_inc_obs", "aux_inc_pol")` are allowed in `missing_keys` on `--init-from /ema_3000M.pt` and stripped in `ExternalOpponentManager._load_idx` / `StratifiedPFSPLeague` so frozen `M4` opponents load cleanly.
- **Overhead**: `~69k` params (`103k` with `aux_inc_pol`, `<1%` of `10.9M`), `<1.5%` FLOPs, `<40 MB` VRAM.

---

### 1.3 Concrete Stage A Training Schedule: 4-Map Fast Pilot vs Full 10-Map Scale-Up

#### Why Start with the 4-Map Fast Pilot (`plan3a, plan5a, plan6a, plan8a`)?
- At Track #2's verified A100 throughput (`130.6M dec/h` self-play / `114.1M dec/h` at `pool=0.50`), a 4-map pilot delivers **`2.5×` denser per-map experience** than 10-map on the 4 highest-prior maps where `#20` telemetry shows `M4 3B` is weakest or most sponsor-rich (`plan6a` 11.0 VP, `plan3a` 11.4 VP & 5.5 sp/g, `plan5a` 5.6 sp/g, `plan8a` 6.1 sp/g & 33% An-1st).
- It lets us reach the **Hard Dev `20261300` Oracle Gate in just `5.5–7.5 GPU-h`** (a single A100 session!) before committing any 10-map or Stage B budget.

#### Exact Stage A1 + A2 Hyperparameter Table (Every Historical Pitfall #1–#4 Enforced)

| Parameter | Stage A1: Pure Mirror Co-Adaptation (`E_S_A1`) | Stage A2: Calibrated `M4` Ladder (`E_S_A2`) | Pitfall Guard |
|---|---|---|---|
| **Init** | `--init-from /ema_3000M.pt` | `--init-from <A1_best>/ema_400M.pt` | Fresh `obs_*` + `aux_inc_*` attached cleanly |
| **Mask** | `--forbid-upgrade-actions build` | `--forbid-upgrade-actions build` | Dual-side `ratio == 1.0`, opp unmasked `()`! |
| **Maps (Pilot / Full)** | `plan3a,plan5a,plan6a,plan8a` *(Full: `10maps`)* | Same (`4maps` → `10maps` after Gate) | Mirror first; no `plana` stomp bias |
| **Opponent Pool** | **`--pool-fraction 0.0`** (100% pure mirror!) | **`--pool-fraction 0.50`** + `--opp-ladder-ckpts` (`1B,2B,3B` or `500M,1B,2B,3B`) | **Pitfall #3**: avoids `<25%` WR step-0 stomp collapse in A1; locks `40%–55%` WR sweet spot in A2! |
| **Decisions (Pilot)** | **`300M–400M`** (`2.3–3.1 GPU-h` @ `130.6M/h`) | **`300M–500M`** (`2.6–4.4 GPU-h` @ `114.1M/h`) | Total Pilot = **`4.9–7.5 GPU-h`** |
| **Decisions (10-Map Scale)** | Warm-start from 4-map `E_S_A2`: **`400M`** (`3.1h`) | **`400M`** 10-map `M4` ladder (`3.5h`) | Saves `~3h` vs cold 10-map `600M+600M` |
| **Batch / Epochs** | `2×2048×32`, **`mb=2048`**, `ep=1`* | `2×2048×32`, **`mb=2048`**, `ep=1`* | **Pitfall #1**: NEVER `mb=4096`! |
| **LR & Warmup** | **`1.0e-4 → 3.0e-5`**, `warmup=96` (`~12.6M`) | **`6.0e-5 → 1.5e-5`**, `warmup=64` (`~8.4M`) | **Pitfall #4**: 2.5× safer than Phase 0 `2.5e-4`, 6.5× safer than cold `r4` `6.5e-4` |
| **Entropy** | **`0.0085 → 0.0055`** (no artificial `uem` blowup) | **`0.0055 → 0.0040`** | Controlled exploration without `Cards`-spam |
| **EMA** | `decay=0.994`, **`--ema-init-updates 500`** (`obs_warmup=True`) | `decay=0.995`, **`--ema-init-updates 1000`** | Prevents cold-AdamW shock overwrite (`#17` Bug #4) |
| **Online `V_obs`** | `--use-obs-value --obs-val-coef 0.25 --obs-distill-weight 0.50 --obs-val-dropout 0.10` | Same (continues refining on `E_S` states!) | Track #2 split `obs_only_params` grad-clipping (`#33`) |
| **Aux Income/Pot** | `--use-inc-aux` (`w_world=0.15, w_obs=0.15, w_pol=0.0` default [or `0.05` after `2M` detach warmup], `aux_boot_weight=0.25` after `2M` fast-warmed EMA!) | Same (`ema.ema` TD bootstrap, mid-break boundary guard) | **Pitfall #2**: ZERO reward shaping; **P0-T4.2 / P1-T4.5** guarded! |
| **Compile / Flags** | `--fused-adam --compile-set-blocks --compile-hex-gnn --compile-trunks --compile-score-opts --pack-len-align 16` | Same **`+ --compile-opp`** | Track #2 verified `36.3k` / `31.7k` dec/s (`<5 GiB` VRAM) |

*\*Note on `ep=1` vs `ep=2, vep=1, kl=0.015`: if Track #2's optional 100M `ab_track2_epochs.py` proves `ep=2, vep=1` achieves strictly higher `ELO/GPU-h`, switch Stage A to `ep=2, vep=1, kl=0.015` (adjusting wall-clock by `1.49×`). Otherwise keep verified `ep=1` (`36.3k dec/s`).*

#### Exact Stage A2 Ladder Rung Selection & Anti-Stomp Rule (`#57` Verified Checkpoints)
1. **Before launching Stage A2**, run a quick 60-second Dev `20261300` placement eval (`40 deals = 80g` across the 4 pilot maps) of `E_S_A1` against the verified `M4` ladder rungs from `#57`:
   - `r2_m4_10map_1b/ema_500M.pt` (`0a95c5728c68`)
   - `r2_m4_10map_1b/ema_1000M.pt` (`89dc486fd357`)
   - `r2_m4_10map_3b/ema_2000M.pt` (`15b8e1955c30`)
   - `r2_m4_10map_3b/ema_3000M.pt` (`1788a797c32c`)
2. **Start Stage A2 at the highest rung where `E_S_A1` scores `>= 40%` WR** (e.g., if `E_S_A1` is `44%` vs `1B` and `31%` vs `2B`, start at `1B` → auto-promote `1B → 2B → 3B` via `--opp-ladder-promote-wr 0.50 --opp-ladder-eval-every-m 50 --opp-ladder-eval-deals 50 --opp-ladder-final-weights 10,20,70`).
3. **Hard Pitfall #3 Circuit Breaker**: if live `VsOpp WR` ever stays `< 32%` for `>= 40` updates, step down one rung (`3B → 2B` or `2B → 1B`); NEVER train on `< 30%` stomp games or `> 75%` crush games!
4. **Stage A2 Exit Telemetry (Masked AND Unmasked)**:
   - Evaluate `E_S_A2 (masked)` AND `E_S_A2 (unmasked, override forbid=())` vs `M4 3B` on Dev `20261300`.
   - Record unmasked `up_sponsors` rate on all 4 pilot maps (confirming `E_S_A2` genuinely prefers `Sponsors II` in its own `pol_tail` weights rather than relying on the mask, avoiding Sprint 4A instant snap-back!).

---

### 1.4 Low-Cost 2-Shield Worker (`W2@1w`) Probe on `plan2a` / `plan6a`

Because `#20` found `M4 3B` takes `W2@1w` **0.0% (0/279)** even on `plan2a` (`60` opps) and `plan6a` (`40` opps), we test `W2@1w` via a cheap **2-tier falsifiable probe** before committing any multi-map training budget:

- **Tier 1 — Zero-Training `MacroSearch v4.2` Forced-Candidate Probe (`~25–35 min`, `0` training)**:
  - Run `M4 3B` on `50 deals × 2 maps = 100 deals` (`plan2a`, `plan6a`, Dev `20261300+`), capturing the first ~100 real `Frame::UpgradeOrWorker` states with `workers == 1`.
  - At each captured state $s$, force **2 paired root branches** — `a_W = ActionKey::Worker` vs `a_U = best_upgrade` (usually `Build II` or `Animals II`) — across **`K_det = 16` Paired-CRN public determinizations**, running **16-ply `MacroSearch v4.2` (`K=24`)** on BOTH branches so the search *actually exploits* the 2nd worker over the next ~8 turns (mitigating the Sprint 4A blind-continuation bias!), plus full-game rollout to `state.over`!
  - Measure: mean $\Delta Q_{\text{v4.2}}(a_W - a_U)$, fraction of frames with $\Delta Q_{\text{v4.2}} > +1.0\text{ VP}$, and correlation with opening state features (e.g. `Association` in slot 4–5, early Conservation 2 before Break 1).
- **Tier 2 — Conditional 100M Single-Branch Pilot (`~45 min` at `130.6M dec/h`)**:
  - **Trigger**: ONLY run if Tier 1 finds `>= 15%` of `W2@1w` frames have $\Delta Q_{\text{v4.2}} > +0.5\text{ VP}$ (or mean $\Delta Q > -2.0\text{ VP}$ despite zero training), **OR** if `E_S_A1` organically adopts `W2@1w > 5%` on `plan6a`!
  - **Mechanism**: 1-line extension to the dual-side mask (`--forbid-uow-upgrade-at-1w`): masks `ActionKey::Upgrade(*)` whenever `ctx0 == WORD_UPGRADE_OR_WORKER_ID` AND `workers == 1` (leaving `ActionKey::Worker` as the single legal option, exact `ratio == 1.0`), trained `100M` mirror on `plan2a,plan6a` (`45 min`) → run the exact same Split-Determinization Oracle Gate against `M4 3B`. If `< +1.0 VP` portfolio gain on `plan2a/plan6a`, **STOP** cleanly (zero further W2 compute).

---

## 2. Hard Dev `20261300` Oracle Gate (Mandatory Go/No-Go Before ANY Stage B Compute)

### 2.1 Why Naive `max(VP(E_B), VP(E_S))` Is Statistically Invalid
Evaluating `E_B` and `E_S` once per deal and taking `max(VP_B, VP_S)` suffers severe **winner's curse / hindsight draw leakage**: even two *identical* noisy policies produce a fake `+4 to +6 VP` "portfolio gain" purely from picking whichever happened to draw better cards.

### 2.2 Exact Leak-Free Split-Determinization Paired-CRN Oracle Protocol (`ActionDraft`-Aware, Batched in Rust!)
On Dev `20261300` (`N_deals = 100` deals across the 4 pilot maps = `25 deals/map`, `200` opening seats; scaled to `100` 10-map deals if running full 10-map):
1. **Strict `ActionDraft` → `SetupKeep` Public Conditioning (`P1-T4.3`, `engine.rs:136, 2013-2034, 2442-2463`)**:
   - In Marine Worlds, 8 hand cards + 2 final cards are dealt **ONLY AFTER** the 3-round `ActionDraft` finishes (`personal_setup:2442`).
   - **Primary Split-Det Portfolio Gate**: Advance `ActionDraft` using neutral `M4 3B` (`z=0`, matching `M4-Cond` 1-to-1!), then pause **Seat 0 strictly at `to_move == 0 && Frame::SetupKeep { player: 0 }`** and **Seat 1 strictly at `to_move == 1 && Frame::SetupKeep { player: 1 }`** (strictly AFTER Seat 0 finishes `SetupKeep`, BEFORE any main-deck draws!). Freeze ONLY `seat s`'s legal public state (own map, own 8 hand cards, own 2 final cards, drafted variants, base projects, opening display, opponent map). All hidden zones (deck order, opponent hand/finals) are determinized via Track #1's **0-bit Zero-Leak `constrained_determinize_v2`**.
   - **Mandatory Companion Full Step-0 Report**: ALSO report full Step-0 (`ActionDraft`-included) standalone paired H2H `E_S` vs `E_B` (`100 deals = 200g`) so Marine Action Variant draft synergy (which a neutral `M4 3B` draft cannot capture!) is transparently measured alongside the `SetupKeep` Split-Det Gate!
2. **Disjoint Selection Split (`K_sel = 8` worlds, seeds `det_0..det_7`)** via batched Rust **`OpeningDetEvalRunner`** (`B=1024–2048` packed obs, `P0-T4.1`):
   - Play **Paired-CRN Greedy (`temp=0`)** games of `E_B` (`M4 3B`) vs fixed `M4 3B` AND `E_S` (`M4-SponII`) vs fixed `M4 3B` on the **exact same 8 determinized worlds** (`w = 0..7`).
   - Compute public `SetupKeep` expected advantage:
     $$\widehat{\Delta \text{EV}}_{\text{sel}}(d, s) = \frac{1}{K_{\text{sel}}} \sum_{w=0}^{K_{\text{sel}}-1} \Big( \text{VP\_margin}(E_S, w) - \text{VP\_margin}(E_B, w) \Big)$$
   - Select archetype **strictly from `K_sel`** (zero access to true hidden deck or eval split!):
     $$\hat{a}^*(d, s) = \begin{cases} E_S & \text{if } \widehat{\Delta \text{EV}}_{\text{sel}}(d, s) > +1.0\text{ VP} \\ E_B & \text{otherwise} \end{cases}$$
3. **Strictly Held-Out Evaluation Split (`K_eval = 8` DISJOINT worlds `det_8..det_15` + True Un-Determinized Deal `d`)**:
   - Score $\pi_{\text{port}}(d, s) = \hat{a}^*(d, s)$ vs `E_B` (`M4 3B`) on:
     - **(a) True deal `d`** (200 real games, deal-clustered paired VP ± SE & WR 95% CI, `fail=0, trunc=0`);
     - **(b) Disjoint `K_eval = 8` worlds** (`1,600` games, `2.8×` tighter SE for fast high-power decision making!).
   - **Null-Hypothesis Check**: Because `K_sel ∩ K_eval = ∅` and neither sees true hidden deck `d`, two identical policies give **exact `0.00 ± SE VP`** expected gain (ZERO winner's curse!).
4. **Search Survival Cross-Check (~13 min A100 / ~25 min L4)**: On the top `20` `E_S`-selected deals + `20` `E_B`-selected deals (`80g`), run `MacroSearch v4.2` (`K=24` fast mode) with `E_S` vs `E_B` to confirm the portfolio advantage is NOT an artifact of 0-sim Greedy myopia.

**Compute Cost of Entire Oracle Gate (Using `OpeningDetEvalRunner`, `G1` exact `358 dec/g`)**:
- Greedy split (`200 seats × 16 worlds × 2 policies + 200 true = 6,600g` = **`2.36M` decisions** batched at `B=1024–2048` packed `PolicyOnly` @ `~35–45k dec/s` A100 / `~18–25k dec/s` L4): **`~1–2 min` A100 (`~2–3 min` L4)**!
- Plus `v4.2` search survival cross-check (`80g` @ `~10 s/g` A100 / `~19 s/g` L4): **`~13 min` A100 (`~25 min` L4)**. Total: **`~15 min` A100 / `~28 min` L4**!

### 2.3 Hard Falsifiable Go / Pivot / Stop Rules

| Outcome Band | Unbiased Split-Eval Portfolio Gain (`ΔVP_port`) & Criteria | Mandatory Action |
|---|---|---|
| **PASS — GO TO STAGE B** | **`ΔVP_port >= +1.5 VP`** (`p < 0.05` deal-clustered on `K_eval` & positive on true deal) **AND** `E_S` wins `>= 20%` of opening seats by `ΔEV > +2.5 VP` **AND** unmasked `E_S` retains `>= 70%` `Sponsors II` | Proceed to 10-map `E_S` scale-up (if on 4-map pilot) + **Stage B Unification** (`B2` + `B1` race)! |
| **CONDITIONAL PIVOT** | **`+0.5 VP <= ΔVP_port < +1.5 VP`** (real niche gain on sponsor-heavy openings, e.g. `plan8a/5a`, but modest average) | **Skip Stage B1 distillation/PPO**; keep `E_S` strictly as a lightweight **Dual-Archetype Search Root Branch (`B2-lite`)** on high-prior maps, and invest remaining GPU-h into Track #3 (`Vrank-M4`)! |
| **HARD STOP** | **`ΔVP_port < +0.5 VP`** OR standalone `E_S` WR vs `M4 3B` `< 40%` on pilot maps | **STOP Track #4 immediately** (zero Stage B compute!). Document empirical finding and redirect 100% of remaining multi-day A100 hours to Track #3 (`Vrank-M4`) & `M5` architecture. |

---

## 3. Stage B: Leak-Free Conditional Unification (`M4-Flex` vs `M4-Cond`)

### 3.1 Anti-Hindsight-Leakage Dataset & Full-Trajectory Coverage Protocol

#### A. Disjoint Training Seeds & Multi-World `ΔEV` Teacher Labeling
- **Seeds**: `N_deals = 3,000–5,000` fresh deals (`seed >= 20400000`, strictly disjoint from Dev `20261300` and Holdout `20261209/20261219/20262000`).
- **Balanced Opponent Labeling (`K_det = 12` Paired-CRN worlds per opening seat)**:
  - For each opening seat `(d, s)` at `Turn 0` (`SetupKeep`, strictly public opening state determinized cleanly!), evaluate BOTH `E_S` and `E_B` on the **exact same 12 worlds**: **`6` worlds vs frozen `E_B` (`M4 3B`) + `6` worlds vs frozen `E_S` (`M4-SponII`)**!
  - *Why 50/50 `{E_B, E_S}` opponents instead of `100% E_B`?* Labeling solely vs `E_B` ignores `E_S` mirror matchups and can skew labels toward counter-`E_B` cheese rather than Nash-robust conditional play.
  - Compute expected advantage $\widehat{\Delta \text{EV}}(d, s) = \frac{1}{12}\sum_{w=1}^{12}(\text{VP\_margin}(E_S, w) - \text{VP\_margin}(E_B, w))$ and its paired standard error $\text{SE}_{\Delta}$.
- **Strict Confident-Label Filter (Eliminates Bimodal Policy Averaging!)**:
  - `label = S` (`Sponsors II` teacher `E_S`) **ONLY IF** $\widehat{\Delta \text{EV}} > +2.5\text{ VP}$ **AND** $\widehat{\Delta \text{EV}} / \max(\text{SE}_{\Delta}, 0.5) > 1.5$.
  - `label = B` (`Build II` teacher `E_B`) **ONLY IF** $\widehat{\Delta \text{EV}} < -2.5\text{ VP}$ **AND** $|\widehat{\Delta \text{EV}}| / \max(\text{SE}_{\Delta}, 0.5) > 1.5$.
  - **Ambiguous deals (`|\widehat{\Delta \text{EV}}| <= 2.5 VP` or `|t| <= 1.5`)**: **strictly excluded from Stage B1a hard distillation** (kept for Stage B1b free PPO where RL naturally resolves close marginal positions without forcing contradictory teacher targets!).
- **Collection Cost (`OpeningDetEvalRunner`, `P0-T4.1`, exact `G1` `358 dec/g`)**: Run `4,000` opening seats (1 seat/deal across `4,000` deals, 50/50 Seat 0 & Seat 1 paused at `to_move == s && Frame::SetupKeep { player: s }`) × `K_det = 10` (`5 vs E_B + 5 vs E_S`) × `2` = `80,000` Greedy games = **`~28.6M` decisions**. Batched at `B=1024–2048` packed `PolicyOnly` inside Rust **`OpeningDetEvalRunner`** (`~35–48k dec/s` on A100 / `~18–25k dec/s` on dedicated L4), full dataset labeling takes **`~10–14 minutes` on A100 (`~19–26 minutes` on dedicated L4)**!

#### B. Exact Trajectory Window (Handling `ActionDraft`, the 19.3–33% Animals-First Games, AND Post-Fork Execution!)
Two subtle failure modes would ruin naive Stage B distillation if overlooked:
1. **Trap 1 (Truncating at `1stUpg` misses `Animals-1st` games; skipping `ActionDraft` starves `B1`)**: `#20` shows **19.3% overall** (and **30–33%** on `plan7a/plan8a`!) upgrade `Animals II` FIRST (`T5–T7`) and only fork between `Build II` vs `Sponsors II` at **`2ndUpg` (`T10–T16`)**. Stopping distillation at `1stUpg` would leave `T6–T15` un-distilled and cause bimodal action averaging right before the Build-vs-Sponsors decision! Moreover, `ActionDraft` precedes `SetupKeep` (`engine.rs:2013-2034, 2442-2463`): **`B1` (`M4-Flex`)** needs `ActionDraft` included in Zone 1, whereas **`B2` (`M4-Cond`)** explicitly uses neutral `z=0` during `ActionDraft` and routes `z* ∈ {1, 2}` strictly at `Frame::SetupKeep { player: seat }` once the 8 hand + 2 final cards are dealt!
2. **Trap 2 (Omitting post-fork `Sponsors II` frames causes Turn 7–33 Sprint 4A collapse)**: If `M4-Flex` is warm-started from `M4 3B` and only distilled on `Turn 0 → upgrade fork`, then once `M4-Flex` picks `Sponsors II` at Turn 6, its Turn 7–33 weights are still `M4 3B`'s `Build II` mid/late-game weights (which have never seen `Sponsors II == 1` in `scalars`!) and will immediately misplay the rest of the game!

**Exact Two-Zone Trajectory Dataset Specification** (collected on the true deal using the winning teacher `T ∈ {E_B, E_S}` for every confident opening seat):
- **Zone 1 — Pre-Fork Conditional Window (`ActionDraft` [for `B1`] → `SetupKeep` through the exact step where `(upgraded & (BUILD_BIT | SPONSORS_BIT)) != 0` + 2 follow-up turns, weight `1.0`)**:
  - Covers `ActionDraft` (for `B1`), `SetupKeep`, early enclosures/sponsors, **all `Animals-1st` intermediate turns (`T6–T15`)**, AND the Build-vs-Sponsors upgrade frame itself!
  - Because Zone 1 is strictly filtered to confident openings (`|ΔEV| > 2.5 VP, |t| > 1.5`), there is ZERO conflicting supervision on ambiguous openings.
- **Zone 2 — Post-Fork Execution Window (all decisions AFTER `(upgraded & (BUILD_BIT | SPONSORS_BIT)) != 0` to `state.over`, weight `1.0`)**:
  - Collected from `E_B` on `label=B` games (where `BUILD_BIT == 1, SPONSORS_BIT == 0`) AND from `E_S` on `label=S` games (where `SPONSORS_BIT == 1, BUILD_BIT == 0`).
  - Because the `upgraded` bitmask in `scalars` is **100% disjoint** between `Build II` and `Sponsors II`, Zone 2 has **zero bimodal ambiguity** and teaches full Turn 7–33 `Sponsors II` mastery alongside preserved `Build II` mastery!
- **Pitfall #11 (Sprint 4B) Anti-Base-Rate-Distortion Guarantee**:
  - Strict **`w = 1.0` unweighted forward KL** on EVERY decision in Zone 1 + Zone 2 (ZERO `4×–8×` upsampling on upgrade frames!):
    $$\mathcal{L}_{\text{distill}} = \mathbb{E}_{s \sim \mathcal{D}} \Big[ \mathrm{KL}\big(\pi_T(\cdot|s) \,\|\, \pi_\theta(\cdot|s)\big) + 0.25\,\|V_{\text{world},\theta}(s) - V_{\text{world},T}(s)\|^2 + 0.25\,\|V_{\text{obs},\theta}(s) - V_{\text{obs},T}(s)\|^2 \Big]$$
  - Class balance: downsample the majority label (`B` or `S`) at the *opening-deal* level only if minority share `< 25%` (cap ratio at `<= 3:1`), NEVER by upsampling single decision frames!
  - Held-out distillation validation (`200` confident Dev `20261300` deals): monitor **`val_kl_B`**, **`val_kl_S`**, **`val_ent`**, **`val_cf`** (confirmation retention on `E_B` states), and **`val_cond_upg_acc`** (`P(pick SponII | label=S)` vs `P(pick BuildII | label=B)`).

---

### 3.2 Unification Architecture Comparison & Exact Spec (`Option B1: M4-Flex` vs `Option B2: M4-Cond`)

| Dimension | Option B1: `M4-Flex` (Single Unconditioned Net + Free PPO) | Option B2: `M4-Cond` (1-Bit Style FiLM + Dual-Archetype Search / Router) |
|---|---|---|
| **Architecture** | **100% identical `M4 3B` `FastArkNovaPPONet`** (`0` new inputs, `0` ABI changes) | Tiny zero-init `style_emb: Embedding(3, 256)` (`0=auto, 1=Build, 2=Spon`) → FiLM `(1+γ(z))⊙h + β(z)` on `policy_trunk`, `value_trunk`, `obs_value_trunk` (`~200k` params; `z=0` gives `frozen_drift == 0.0`!) + `32k`-param Turn-0 Router Head `P(z=2 \| s_obs)` |
| **Bimodal Mode Averaging Risk** | Moderate (mitigated by `|ΔEV|>2.5` filter + B1b free PPO, but marginal Turn 0–10 states can still blur) | **ZERO** (`z=1` strictly distills `E_B`, `z=2` strictly distills `E_S` across 100% of deals!) |
| **Mid-Game Draw Adaptation (T1–T14)** | **Native!** Can start `Animals-1st` and switch Build vs Sponsors based on Turn 2–10 draws | Turn-0 fixed `z*` by default; supports optional 1× re-evaluation right before `1stUpg` / `2ndUpg` |
| **Stage B Compute** | `~20 min` offline KL distill (`B1a`) + **`200M–400M` zero-forcing free PPO (`B1b`, `1.8–3.5 GPU-h`)** | **`~25 min` conditional KL distill (`B2a`)** + optional `100M` per-style polish (`0.9 GPU-h`); **zero PPO collapse risk**! |
| **Search (`MacroSearch v4.2`) Integration** | Drop-in 0-change replacement for `M4 3B` | **Zero Cross-Head Value Bias (`P1-T4.4`)**: Play `ActionDraft` with `z=0`; at `SetupKeep`, evaluate `z=1` vs `z=2` via **pure full-game Greedy `PolicyOnly` rollouts to exact `state.over == true` (ZERO `V_leaf` calls!)** over `K=16` Paired-CRN worlds (`16×2×358 = 11,456` PolicyOnly states = **`~0.15–0.30s` once/game A100 / `~0.35–0.60s` L4** via `OpeningDetEvalRunner`), lock `z*` for the game! 0-sim Greedy uses the `32k` Turn-0 Router Head! |
| **Track #3 (`Vrank-M4`) Compatibility** | 100% native | 100% native (value refiner simply reads FiLM-conditioned `v_state / o_state`) |

#### Exact Phase B1b Zero-Forcing Free PPO Recipe (For `M4-Flex`)
- **Init**: `--init-from <B1a_distilled_ckpt> --forbid-upgrade-actions ""` (**STRICTLY ZERO upgrade mask, ZERO forcing, ZERO upgrade reward shaping!**).
- **Opponent Mix (`--pool-fraction 0.50`)**: `50%` self-play + **`25%` frozen `E_B` (`M4 3B`, unmasked) + `25%` frozen `E_S` (`M4-SponII`, masked)** via `--fixed-opp-ckpts M4_3B,E_S --fixed-opp-weights 50,50 --compile-opp`!
  - *Why BOTH `E_B` and `E_S` in the opponent pool?* Facing both archetypes keeps learner WR inside the `45%–55%` Pitfall #3 sweet spot AND prevents `M4-Flex` from drifting back into either single-archetype extreme!
- **Conservative Fine-Tune Schedule**: `200M–400M` (`1.8–3.5 GPU-h`), `mb=2048`, `ep=1`, `lr = 5.0e-5 -> 1.5e-5`, `warmup=64`, `ent = 0.0055 -> 0.0040`, `ema_decay = 0.995`, `--ema-init-updates 1000`, online `V_obs` (`obs_val_coef=0.25, obs_distill_weight=0.50`) + `aux_inc` active.
- **Collapse Telemetry (Diagnostic Only)**: Log per-map `upgrade_rates` every 10 updates; save milestones every `50M`.

#### Recommended Execution Order (Race `B2` vs `B1` on Dev `20261300`)
1. **Run `B2` (`M4-Cond`, `~25 min`) FIRST**: instantly verifies the zero-averaging unified upper bound on Dev `20261300` (both 0-sim Greedy with Turn-0 Router AND `MacroSearch v4.2` with Turn-0 dual-archetype selector) with zero risk of PPO collapse.
2. **Run `B1` (`M4-Flex` `B1a → B1b`, `~2.0–3.8h`) SECOND**: tests whether a single unconditioned network + zero-forcing free PPO matches or beats `B2` via mid-game draw adaptivity.
3. **Select Winner strictly by Dev `20261300` paired WR/VP** (both 0-sim Greedy and `MacroSearch v4.2`), then advance **ONLY the single winner** to the one-shot Holdout `20261209 / 20262000` gate!

---

## 4. Exact Evaluation, Telemetry & Pitfall Verification Contract

### 4.1 Pure Playing-Strength Gate (ZERO Hardcoded Upgrade-Rate Pass/Fail Traps!)
- **Primary Pass/Fail Criterion**: Strictly held-out **`seed=20261209` (200g) + `seed=20262000` (400g)** paired H2H vs frozen `M4 3B` (`/ema_3000M.pt`), **100% pure strength**:
  1. **0-sim Greedy** (`eval_ladder.py`, 10-map mirror, `fail=0, trunc=0`): statistically significant `+VP` (`p < 0.05`) and `WR > 50%` (no map regression > `-2.0 VP` on `map0/plana`).
  2. **`MacroSearch v4.2` (`Gen4_Titan`, equal wall-clock/NN budget, `v_obs_priv_leak == 0.0`, `fail=0, trunc=0`)**: statistically significant `+VP` (`p < 0.05`) vs `M4 3B + MacroSearch v4.2`.
- **NO hardcoded target upgrade percentages** (e.g., we NEVER fail a model if optimal play picks `Sponsors II` 12% on `map0` and 58% on `plan8a` — pure WR/VP governs!).
- **Diagnostic Telemetry ONLY** (logged automatically via Track #2's upgraded `eval_ladder.py` `by_map[m]["audit"]`):
  - Per-map 5-card `upgrade_rates`, `1stUpg` distribution, `W2@1w` pick rate, `avg_vp`, `avg_turns`, `pavilion_share`, `kiosk_avg`, `rhythm` (`T10`, `Bk2`, `1stProj`, `1stUpg`), AND **Conditional Calibration Telemetry** on held-out Dev `20261300` (`P(pick SponII | ΔEV_oracle > +2.5)` vs `P(pick SponII | ΔEV_oracle < -2.5)`).
- **Mandatory Iron Law #5 Reporting**: `WR [95% CI]`, `paired_VP ± SE (t, p)`, `fail=0, trunc=0`, throughput (`dec/s`, `s/g`, `ms/dec`, `NN/dec`), `v_obs_priv_leak == 0.0`, and per-map behavioral audit.

### 4.2 Complete 14-Dead-End Verification Matrix

| Historical Dead-End / Pitfall | Track #4 Structural Guardrail |
|---|---|
| **#1 (`mb=4096` halves grad steps)** | Strictly `minibatch_size=2048` across Stage A1, A2, and B1b. |
| **#2 (Intermediate reward shaping)** | ZERO reward shaping! All 12 canonical income/potential targets are strictly auxiliary prediction heads (`aux_inc_{world,obs}` + optional `2M`-detached `aux_inc_pol`), NEVER touching `adv/ret_win/GAE`. |
| **#3 (`plana` crush / extreme WR collapse)** | Stage A1 uses 100% pure mirror (no step-0 `M4 3B` stomp); Stage A2 starts at the calibrated `M4` ladder rung (`40%–55%` WR sweet spot) with circuit breaker `<32%`; Stage B1b faces `50%` selfplay + `25% E_B` + `25% E_S`. |
| **#4 (Phase 0 high-LR / high-ent / cold EMA)** | Conservative LR (`1.0e-4` A1 → `6.0e-5` A2 → `5.0e-5` B1b), long warmup (`64–96` upds), gentle ent (`0.0085→0.0040`), warm `--ema-init-updates 500/1000` + `obs_warmup=True` covering BOTH `obs_*` AND `aux_inc_*` (`P0-T4.2`). |
| **#5 (`vobs` leakage / silent fallback)** | Track #2 P0 guards (`obs_only=True` raises `ValueError`, `obs_value_trunk` & `aux_inc_obs` on `inputs.detach()`, split `obs_only_params` grad-clipping, `v_obs_priv_leak == 0.0` asserted). |
| **#6–#8 (`v18` ABI / `GameState` / Oracle drift)** | Reuses Track #3's exact zero-cost `PublicEvent::{BreakIncomeBegin, BreakIncomeEnd}` (0 bytes in `GameState`); `v18` `feature_hash` frozen; 90/90 Oracle `0.0` diff & `/ema_3000M.pt` `frozen_drift == 0.0` preserved. |
| **#9 (Static search heuristics ceiling)** | Track #4 genuinely expands neural policy + economic representation diversity rather than adding brittle search heuristics. |
| **#10 (Sprint 4A single-node forcing collapse)** | Stage A builds full Turn 0–33 `Sponsors II` co-adaptation over `600–900M` before unmasking; verified by unmasked `E_S` retention check `>= 70%` AND `W2@1w` Tier 1 search-lookahead probe. |
| **#11 (Sprint 4B 4×–8× upsampling base-rate distortion)** | Stage B distillation uses strictly unweighted `w=1.0` forward KL across full Zone 1 + Zone 2 trajectories (zero frame upsampling!), monitoring `val_ent` & `val_cf`. |
| **#12 (Sprint 4B small-data offline distillation on saturated single-map 3B)** | Stage B runs ONLY if Hard Dev Oracle Gate proves `>= +1.5 VP` portfolio headroom, distills `3k–5k` multi-world confident deals across pre+post-fork zones, and unlocks zero-averaging `M4-Cond` (`B2`, pure full-game `PolicyOnly` Turn-0 routing) alongside `B1`. |
| **#13 (Sprint 4B `Vsharp28k` MSE saturation)** | Online `V_obs` uses `0.50` `V_world` teacher distillation + `0.10` dropout; Stage B distills matched `V_world`/`V_obs` (and pairs cleanly with Track #3 `Vrank-M4` anchor `λ_anc`!). |
| **#14 (Small-batch search / 60M cooldown futility)** | All Dev/Oracle gates batch `n_deals >= 25–100` (and `B=1024–2048` inside Rust `OpeningDetEvalRunner`); Stage A/B budgets are `300M–900M`, not futile 60M cooldowns. |

---

## 5. Implementation Scope & Compute Summary (Synced with `TRACK3_4_EXECUTION_PLAN.md` & `#60` Dedicated L4)

### Minimal Clean Code Additions (Staged Isolated Under `opt_pipeline/track4_archetype/`)
1. `crates/arknova-core/src/engine.rs` (shared directly with Track #3): zero-cost `PublicEvent::{BreakIncomeBegin, BreakIncomeEnd}` at `engine.rs:2206` & `2251`.
2. **`crates/arknova-search/src/opening_det_eval.rs` + `arknova-py` binding (`P0-T4.1`, ~150 LOC NEW)**: Batched Rust **`OpeningDetEvalRunner`** — advances neutral `ActionDraft`, pauses Seat 0/1 strictly at `to_move == s && Frame::SetupKeep { player: s }`, spawns `K_det` Zero-Leak public determinizations via Track #1's `constrained_determinize_v2`, and runs batched packed-obs (`B=1024–2048`, zero-copy `PinnedStagingBuffer` / `encode_batch_packed_into`) `PolicyOnly` Greedy rollouts to `state.over == true` across Rayon threads (powers Oracle Gate §2.2, Stage B labeling §3.1, AND `B2 M4-Cond` Turn-0 zero-bias routing §3.2!).
3. `crates/arknova-search/src/ppo_env.rs` + `arknova-py/src/ppo_bindings.rs` (+~95 lines): optional `collect_inc_aux` per-step Break/stats arrays, `pre_break_money = None` reset guard in `reset_game`, `boot_in_break_phase2` in `BootstrapMeta`, and `final_appeal` in `FinalAuxTargets` (default off → 0 overhead for standard runs).
4. `python/ppo/gae.py` (+~75 lines): exact `O(T)` backward Bellman recursion + seat-swapped `[n_envs, 2, 12]` `ema.ema` TD bootstrap + `boot_in_break_phase2` zero-mask guard for the 12 canonical `aux_inc` targets.
5. `python/ppo/model_ppo.py` (+~115 lines): `forbid_upgrade_actions` dual-side mask in `_score_options_common` + finite-safe `_score_options_train_core`, `--use-inc-aux` 12-target heads (`aux_inc_{world,obs,pol}` with `2M`-detach warmup guard on `aux_inc_pol`), `_FRESH_HEAD_EMA_PREFIXES` fast-warmup fix in `ModelEMA` (`P0-T4.2`), and Stage B2 optional `style_emb` FiLM + `32k` Turn-0 Router Head.
6. `python/ppo/train_ppo.py` + `eval_ladder.py` (+~95 lines): CLI flags, `ExternalOpponentManager` per-ckpt `forbid_upgrade_actions` + `_INC_AUX_PREFIXES` stripping, `obs_only_params` clipping of `aux_inc_obs`, and `--override-forbid-upgrades` eval switch.
7. New Stage A/Gate/Stage B scripts: `probe_w2_1w.py`, `oracle_gate_track4.py`, `collect_stageb_labels.py`, `distill_stageb.py`.

### End-to-End Hardware Budget: Shared A100 vs Dedicated Colab L4 (`#60`, 24 GiB VRAM, Exclusive GPU/CPU)
*(Hardware transition note `#60`: Dedicated L4 gives exclusive 24 GiB VRAM + exclusive CPU — peak Track #4 VRAM is `<= 6.5 GiB`, leaving `>17 GiB` headroom! Wall-clock on L4 is `~1.8×–2.2×` shared A100, so the **entire 4-map Pilot + Hard Oracle Gate (`~9.5–15.5h` on L4)** fits cleanly inside **ONE 24h dedicated L4 window** with 2-hour backup checkpoints; contingent 10-map scale-up + Stage B runs cleanly on a second 24h L4 window!)*

| Phase | Scope | Shared A100 (`<=6T`) | Dedicated L4 (`24 GiB`, `~2.0×`) | Hard Gate |
|---|---|---:|---:|---|
| **0. `W2@1w` Probe (Tier 1)** | `100` Dev deals `plan2a/plan6a`, `v4.2` `K_det=16` | `0.4–0.6h` | `0.8–1.2h` | `>= 15%` frames `ΔQ > +0.5 VP` → optional Tier 2 (`0.75h` A100 / `1.5h` L4) |
| **1. Stage A1 Pilot (`E_S_A1`)** | 4 maps (`plan3a/5a/6a/8a`), `300–400M` mirror | `2.3–3.1h` | `4.5–6.2h` | Placement eval vs `M4 500M/1B/2B/3B` |
| **2. Stage A2 Pilot (`E_S_A2`)** | 4 maps, `300–500M` calibrated `M4` ladder (`pool=0.50`) | `2.6–4.4h` | `5.0–8.8h` | Unmasked `up_sponsors >= 70%`, `WR >= 40%` |
| **3. Hard Dev Oracle Gate** | `OpeningDetEvalRunner` `K_sel=8/K_eval=8+true` + `v4.2` 80g + Step-0 H2H | **`0.25–0.35h`** | **`0.5–0.7h`** | **`ΔVP_port >= +1.5 VP (p<0.05)` → GO; `< +0.5` → STOP!** *(Pilot Subtotal: `5.6–8.5h` A100 / **`10.8–16.9h` L4 — 1 window!**)* |
| **4. 10-Map `E_S` Scale (if GO)** | Warm-start from 4-map `E_S_A2`: `400M` A1 + `400M` A2 | `6.6h` | `12.5–13.5h` | 10-map Dev Oracle Gate `>= +1.5 VP` |
| **5. Stage B (`B2` + `B1` Race)** | `OpeningDetEvalRunner` `28.6M` labels (`0.2h`/`0.4h`) → `B2` (`0.4h`/`0.8h`) + `B1` (`2.1–3.8h`/`4.2–7.5h`) | `2.7–4.4h` | `5.4–8.7h` | Best Dev `20261300` winner (`Greedy + v4.2`) |
| **6. One-Shot Holdout Gate** | `20261209` (200g dual `46.8 s/g` = `2.6h` A100) + optional `20262000` (400g = `5.2h` A100) | `2.8h` (+`5.2h` 400g) | `5.5h` (+`10.0h` 400g) | Pure WR/VP superiority (`p < 0.05`, `fail=0, trunc=0`) |
