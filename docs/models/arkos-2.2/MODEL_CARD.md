# Arkos 2.2 Model Card (`1.80B` 2P Specialist + `Universal 600M` + `MacroSearch v10 / v10-MP`)

> **Official Release**: [`arkos-2.2`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.2)  
> **Scope**:
> - **`Arkos 2.2 (1.80B)`**: 2-Player Marine Worlds Action Draft across **all 25 zoo maps** (`map0`, `plana`, `plan1a–8a`, `plan1–8`, `plant1`, `plan9–14`), symmetric & asymmetric per-seat matchups, with or without promo packs.
> - **`Arkos 2.2 Universal (600M)`**: Full **2P / 3P / 4P × Base / Marine Worlds × Action Draft / No-Draft × Standard / Peaceful × Promo Packs × all 25 maps**.
> - **`Arkos-H2` (Phase B WASM)**: Lightweight offline browser heuristic engine (`36.7 KB` gzipped weights+priors) distilled from Arkos 2.2 zero-leak data for offline casual play on [GitHub Pages](https://1571379714-creator.github.io/arkos-arknova-ai/) *(much weaker in absolute strength than the neural Arkos 2.2 / Universal engines)*.
>
> **Zero-Leak Guarantee**: `frozen_drift = 0.0`, `priv_leak = 0.0` across all 7 public heads (`V_obs v2`, `aux_inc_obs`, etc.) for both `Arkos 2.2 (1.80B)` and `Arkos 2.2 Universal (600M)`.

---

## 1. Published Checkpoints

| Official Name | Filename | Size | SHA256 | Notes |
| :--- | :--- | :---: | :--- | :--- |
| **Arkos 2.2 1.80B (2P Flagship)** | `arkos_2.2_1.80b_vobs_v2.pt` | `233.98 MiB` | `e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e` | `FastArkNovaV21FPNet` (`enc_v21`, `30.42M` params), 2P Marine Draft all 25 maps, `RT-62` pure-MC calibrated zero-leak `V_obs v2` (`ALL Brier=0.1694`, `>=25 ECE=0.0088`) + `MacroSearch v10` (`SemanticSubStrat + C*_Uniform`). |
| **Arkos 2.2 Universal 600M** | `arkos_2.2_universal_600m_vobs_v2.pt` | `276.22 MiB` | `893b8c8617faba773ff6e42b24013c35d92f643c2e6276fa48f0d35f9a82e60e` | `FastArkNovaV21UFPNet` (`enc_v21u`, `max_seats=4`), 2P/3P/4P × Base/Marine × Draft/NoDraft/Peaceful × all 25 maps, `RT-62` pure-MC calibrated zero-leak `V_obs v2` (`ALL ECE=0.0112`, `4P ECE=0.0067`) + `MacroSearch v10 (2P) / v10-MP (3P/4P 1-ply)`. |

---

## 2. Architecture, Rules Alignment & Search Upgrade

### A. Neural Architecture (`FastArkNovaV21FPNet` & `FastArkNovaV21UFPNet`)
- **Feature Encoding (`enc_v21` / `enc_v21u`)**: Packed `fp16/int16` Rust Slab encoder with 17-family 25-map geometry, full public action history, explicit `ReptileHouse` cap (`5`), `#482` water-icon alignment, and lossless zero-initialized architectural graft from `v20w512` (`max|Δlogit| = 0.00e+00` at graft).
- **Training Pipeline**:
  - **`Arkos 2.2 (1.80B)`**: `1.80B` decisions of multi-stage PPO + PFSP + heterogeneous 4-opponent consolidation + pure self-play tail annealing (`MSE v_rl`), followed by `RT-62` frozen-trunk pure Monte-Carlo `V_obs v2` calibration (`n = 248,398`, `frozen_drift = 0.0`, `priv_leak = 0.0`).
  - **`Arkos 2.2 Universal (600M)`**: Multi-seat lossless transfer from `Arkos 2.2` + `600M` balanced 8-mode PPO (`2P/3P/4P × Marine+Draft / Marine+NoDraft / Base / Peaceful`) against unified multi-mode oracle (`python-universal-audit-20261230`, 7,544-step lockstep `0` divergence across all 8 modes), followed by `RT-62` pure-MC `V_obs v2` calibration (`n = 294,719`, `ALL ECE = 0.0112`, `4P ECE = 0.0067`, `frozen_drift = 0.0`, `priv_leak = 0.0`).

### B. `MacroSearch v10` (2P) & `MacroSearch v10-MP` (3P/4P Honest 1-Ply)
- **Production Search Baseline**: Empirically locked `C*_Uniform` (`terminal_anchor_mode=0, soft_term_anchor_turns=2, dynamic_score_center=True`, `Belief=OFF`) + `SemanticSubStrat` (semantic deduplication across `ActAnimals`, `ActAssociation`, `FreeBuild`, `Turn -> Act(Cards)`) + `ReptileHouse / Aviary` Top-1 candidate floor exemption + zero-copy HIP/CUDA Graph execution (`Arkos22GraphRunner`, `0` graph fallbacks across millions of evaluations).
- **4-Tier Search Ladder**:
  - `medium` (`v10_light` / `v10_light_mp`): Lightweight real-time search (CPU friendly, no K=4 halving).
  - `high` (`v10_fast` / `v10_fast_mp`): Default GPU real-time search (`<= 2.5s` cap on GPU / `<= 6s` on CPU).
  - `max` (`v10_pro` / `v10_pro_mp`): Deeper 3-ply (`bpb=3`) in 2P; wider 1-ply in 3P/4P.
  - `ultra` (`v10_apex` / `v10_apex_mp`): Flagship deep search in 2P; widened 1-ply in 3P/4P *(honestly labeled as 1-ply in 3P/4P, never mislabeled as `Gen4_Titan`)*.

---

## 3. Verified Benchmark Results (Paired CRN, All 25 Maps, Disjoint Dev Seeds)

> All matchups below are paired mirror CRN evaluations across all 25 zoo maps (`fail = 0, trunc = 0`, exact two-sided Student-t `p`, full `ALL / Fast / NonFast`, `SD`, `MDE_80%`, and `Pwr@1VP` reported). Note: `100d` / `200d` search tests carry expected `underpowered_at_1vp` warnings (and `16d Fast` warnings at `100d`). All sacred Holdout seeds (`[20261200..20261299]` and `[20262000..20264499]`) remain untouched.

### A. `Arkos 2.2 (1.80B)` — 2P Marine Worlds Action Draft (All 25 Maps)

- **0-Sim (`low`)**:
  - Unseen `1,000d / 2,000g` vs `Arkos 2.0-5.5B` (`v20w512`): **`55.07% WR (p < 1e-6)` | `+3.048 ± 0.497 VP (6.14σ)` | `EF = 4.0116`**.
  - 7-Opponent Ladder (`200d` each): `STRONG_4` avg **`60.91% WR / +6.284 VP`**; `ALL_7` avg **`66.84% WR / +9.847 VP`**.
- **Search Tiers (`MacroSearch v10` vs `Arkos 2.0-5.5B + v4.3`, `0 / 2,787,701` Graph fallbacks)**:

| Tier & Matchup | Deals / Games | WR (`p_wr`) | `Paired ΔVP ± SE` (`t`, `p_vp`) | `SD / MDE80 / Pwr@1VP` | Fast / NonFast (`ΔVP`, `p`) | `EF` | Compute Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flagship**: `v10_apex` vs `5.5B v43_fast` | `200d / 400g` | **`66.00%`** (`5.14e-12`) | **`+8.185 ± 0.915`** (`8.94`, `2.65e-16`) | `12.95 / 2.58 / 19.1%` | `+7.23 (0.009) / +8.37 (6e-15)` | **`4.425 vs 4.122`** | `2.803×` GPU |
| **`ultra`**: `v10_apex` vs `5.5B v43_titan` | `200d / 400g` | **`56.62%`** (`0.00193`) | **`+1.833 ± 0.870`** (`2.11`, `0.0365`) | `12.31 / 2.44 / 21.0%` | `+1.86 (0.341) / +1.83 (0.062)` | `4.326 vs 4.259` | **`1.166×`** GPU |
| **`max`**: `v10_pro` vs `5.5B v43_pro` | `200d / 400g` | `54.12%` (`0.0520`) | **`+2.493 ± 0.931`** (`2.68`, `0.00806`) | `13.17 / 2.62 / 18.6%` | `+5.27 (0.0026) / +1.96 (0.066)` | `4.319 vs 4.229` | **`1.083×`** GPU |
| **`high`**: `v10_fast` vs `5.5B v43_fast` | `100d / 200g` | **`62.00%`** (`4.81e-4`) | **`+6.880 ± 1.511`** (`4.55`, `1.50e-5`) | `15.11 / 4.27 / 10.1%` | `+10.63 (0.0024) / +6.17 (5.1e-4)` | `4.362 vs 4.110` | **`1.160×`** GPU (`1.086×` CPU) |
| **`medium`**: `v10_light` vs `5.5B v5_light` | `100d / 200g` | `56.25%` (`0.0717`) | **`+4.180 ± 1.432`** (`2.92`, `0.00436`) | `14.32 / 4.05 / 11.0%` | `+8.00 / +3.45 (0.0209)` | `ΔEF +0.150` | **`1.149×`** GPU (`1.014×` CPU) |
| **Same-Search**: `1.80B v43_fast` vs `5.5B v43_fast` | `200d / 400g` | **`56.25%`** (`0.00900`) | **`+2.368 ± 0.970`** (`2.44`, `0.0155`) | `13.72 / 2.73 / 17.6%` | `+3.88 / +2.08 (0.0483)` | `ΔEF +0.084` | **`0.875×`** GPU |
| **Cross-Model Generalization**: `Held-Out 4.5B` (`v10_fast+pro`) | `200d / 400g` | `51.75%` | **`+1.992 ± 0.843`** (`2.37`, `0.0190`) | — | Fast / NonFast both positive | `ΔEF +0.076` | — |

---

### B. `Arkos 2.2 Universal (600M)` — Full 8 Modes (2P / 3P / 4P × Base / Marine / Draft / Peaceful)

- **0-Sim 8-Mode Suite A (`100d` each, `2,200g` total vs `Arkos 1.9 Universal 600M`)**: `8/8` modes pass at `p < 1e-6` with both Fast & NonFast maps positive (`2P`: `69.8%–72.8% WR / +12.17..+16.38 VP`; `3P`: `53.2%–56.3% WR / AvgRank 1.57–1.62 / +12.19..+12.37 VP`; `4P`: `46.8%–50.5% WR / AvgRank 1.81–1.92 / +11.85..+15.11 VP`).
- **2P Specialist Retention Suite B (`500d / 1,000g` 0-Sim vs `Arkos 2.2 1.80B`)**: `+0.10 ± 0.66 VP (p = 0.8850)` — zero forgetting.
- **Zero-Leak `V_obs v2` (`RT-62` Pure-MC, `n = 294,719`)**: `ALL Brier = 0.1087 / ECE = 0.0112` (`2P 0.1761 / 0.0221`, `3P 0.0826 / 0.0103`, `4P 0.0580 / 0.0067`; `Marine ECE 0.0103`, `Base ECE 0.0173`), `frozen_drift = 0.0`, `priv_leak = 0.0`.
- **Full-Mode Search Certification (`C0 3/3` & `H0a–d 4/4` A/A mirror exact `0.000`, `0` truncations, `0` Graph fallbacks)**:

| ID | Mode & Matchup | Deals / Games | WR / AvgRank (`p_wr`) | `Paired ΔVP ± SE` (`t`, `p_vp`) | `SD / MDE80 / Pwr@1VP` | Fast / NonFast (`ΔVP`, `p`) | `EF` | Per-Seat GPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C5` | `2P Base`: `v10_fast` vs `1.9 v43_fast` | `100d / 200g` | **`67.25%`** / `1.327` (`1e-6`) | **`+12.19 ± 1.55`** (`7.84`, `<1e-6`) | `15.54 / 4.40 / 9.8%` | `+8.00 (0.007) / +13.98 (<1e-6)` | `4.237 vs 3.818` | `1.237×` |
| `C6` | `2P NoDraft`: `v10_fast` vs `1.9 v43_fast` | `100d / 200g` | **`80.00%`** / `1.200` (`<1e-6`) | **`+17.54 ± 1.28`** (`13.74`, `<1e-6`) | `12.76 / 3.61 / 12.1%` | `+16.75 (9e-6) / +17.69 (<1e-6)` | `4.240 vs 3.640` | `1.235×` |
| `C7` | `2P Peaceful`: `v10_fast` vs `1.9 v43_fast` | `100d / 200g` | **`85.00%`** / `1.150` (`<1e-6`) | **`+21.51 ± 1.55`** (`13.87`, `<1e-6`) | `15.50 / 4.39 / 9.8%` | `+22.41 (1e-6) / +21.33 (<1e-6)` | `4.498 vs 3.732` | `1.361×` |
| `C1` | `3P Marine`: `v10_fast_mp` vs `1.9 v43_fast_mp` | `50d / 150g` | **`56.00%`** / `1.573` (`1e-6`) | **`+12.57 ± 1.54`** (`8.14`, `<1e-6`) | `10.92 / 4.41 / 9.7%` | `+12.97 (0.005) / +12.49 (<1e-6)` | `4.264 vs 3.809` | **`0.978×`** |
| `H1` | `3P Marine`: **`v10_apex_mp`** vs `1.9 v43_fast_mp` | `25d / 75g` | **`72.67%`** / `1.347` (`<1e-6`) | **`+20.99 ± 1.72`** (`12.23`, `<1e-6`) | `8.58 / 5.01 / 8.7%` | `+24.67 (0.010) / +20.29 (<1e-6)` | **`4.468 vs 3.706`** | `3.034×` |
| `C3` | `3P Base`: `v10_fast_mp` vs `1.9 v43_fast_mp` | `50d / 150g` | **`48.33%`** / `1.737` (`0.0002`) | **`+7.47 ± 1.41`** (`5.29`, `3e-6`) | `9.99 / 4.04 / 10.7%` | `+5.33 (0.078) / +8.39 (1e-5)` | `4.061 vs 3.795` | `1.032×` |
| `C2` | `4P Marine`: `v10_fast_mp` vs `1.9 v43_fast_mp` | `50d / 200g` | **`52.75%`** / `1.800` (`0.0`) | **`+14.76 ± 1.08`** (`13.62`, `0.0`) | `7.66 / 3.10 / 14.8%` | `+15.55 (0.0003) / +14.61 (0.0)` | `4.354 vs 3.804` | **`1.004×`** |
| `H4` | `4P Marine`: **`v10_apex_mp`** vs `1.9 v43_fast_mp` | `25d / 100g` | **`61.00%`** / `1.575` (`<1e-6`) | **`+18.76 ± 1.86`** (`10.08`, `<1e-6`) | `9.31 / 5.44 / 8.1%` | `+16.33 (0.042) / +19.23 (<1e-6)` | **`4.462 vs 3.781`** | `2.811×` |
| `C4` | `4P Base`: `v10_fast_mp` vs `1.9 v43_fast_mp` | `20d / 80g` | **`56.25%`** / `1.712` (`0.0`) | **`+13.65 ± 1.35`** (`10.14`, `0.0`) | `6.02 / 3.98 / 10.9%` | `+11.61 (0.0005) / +14.52 (2e-6)` | `4.290 vs 3.799` | **`0.930×`** |
| `C8/C9` | `3P / 4P`: `v10_fast_mp` vs `0-Sim greedy` | `50d` each | `69.7%` / `54.5%` (`<1e-6`) | **`+19.16`** / **`+17.87`** (`13–14σ`) | `10.36 / 8.79` | Fast / NonFast all positive | `4.316` / `4.227` | — |
| `H3/H2` | `3P`: `v10_pro_mp` / `v10_apex_mp` vs `v10_fast_mp` | `50d / 150g` | `37.3%` / `39.7%` | `+0.92` / **`+4.39 (p=5.52e-4)`** | `10.02 / 8.40` | `H2` Fast `+7.29` / NF `+3.84` sig. | `4.127` / `4.214` | `1.70×` / `2.86×` |
| `H6/H5` | `4P`: `v10_pro_mp` / `v10_apex_mp` vs `v10_fast_mp` | `25d / 100g` | `19.0%` / `31.0%` | `+0.70 (0.62)` / `-0.49 (0.76)` | `7.03 / 8.02` | Honest 4P 1-ply self-play plateau | `4.073` / `4.050` | `1.58×` / `2.80×` |

### C. Known Limitations (Honest Scope Disclosure)
1. **4P 1-Ply Ceiling**: In 4-player games, `v10_fast_mp` already captures `+17.87 VP` over `0-Sim greedy` (`52.75% WR / +14.76 VP` vs `1.9`). Widening further to `v10_pro_mp` / `v10_apex_mp` improves performance against weaker opponents (`H4` vs `1.9`: `61.00% WR / +18.76 VP`), while self-play against `v10_fast_mp` plateaus within `±1 VP` due to 3-opponent rollout noise under 1-ply lookahead.
2. **Offline `Arkos-H2` WASM**: Built for zero-backend offline browser play (`36.7 KB` gzipped); it is a lightweight heuristic + causal residual model, significantly weaker in absolute strength than the neural `Arkos 2.2 (1.80B)` and `Arkos 2.2 Universal (600M)` engines.
