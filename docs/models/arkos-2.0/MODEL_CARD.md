# Arkos 2.0 Model Card (`M5-v4-20M`, `4.5B + CRN-RGSC` + `Learned BeliefNet V1`)

> **Official Release**: [`arkos-2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)  
> **Scope**: 2-Player Marine Worlds Action Draft across **all 25 zoo maps** (`map0`, `plana`, `plan1a–8a`, `plan1–8`, `plant1`, `plan9–14`), symmetric & asymmetric per-seat matchups, with or without promo packs. *(For 3P/4P, Base game, non-draft, or peaceful rules, use [`Arkos 1.9 Universal 600M`](../arkos-1.9/).)*  
> **Zero-Leak Guarantee**: `frozen_drift = 0.0`, `max_leak = 0.0` across `V_obs`, `aux_inc_obs`, `BeliefFinal`, `BeliefHand`, and `S2 Uncertainty`.

---

## 1. Published Checkpoints

| Official Name | Filename | Size | SHA256 | Notes |
| :--- | :--- | :---: | :--- | :--- |
| **Arkos 2.0 4.5B Multi-Head (Flagship)** | `arkos_2.0_4.5b_multihead.pt` | `105.22 MiB` | `27e47a526ba0c43d402d8f3cdb8afb1d2da08acceb840ca528df1a8e651a243a` | **Recommended single file**: Frozen `4.5B` `M5-v4-20M` policy + `V_world` + calibrated zero-leak `V_obs` (`ECE=1.43%`) + `Learned BeliefNet V1` (`17-way BeliefFinal` + `16-way BeliefHand` + `S2 Uncertainty`). 100% backward-compatible with `V_obs`-only inference and `MacroSearch v4.3`. |
| **Arkos 2.0 4.5B V_obs (Slim)** | `arkos_2.0_4.5b_vobs.pt` | `96.12 MiB` | `0951e10f8be82d45fa3f290c592a7d702350ff4060a55c328946d7115bcac3f` | Slim compatible package with `Policy + V_world + V_obs` (no BeliefNet weights). |

---

## 2. Architecture & Training Lineage

- **Architecture (`M5-v4-20M`, `20.03M` unified Dense parameters)**:
  - `encode_version = 18` + `v19` 17-family 25-map feature encoding (`max_seats = 2`, `fixed_board_id = None`);
  - `128d` card embeddings (`CountSet 16+4`), `64d × 2L` 3-hop HexGNN, `1024×4` policy trunk / `640×3` value trunk (`state = 384d`), `opt = 192d / pol = 256d`, scalar MSE value head + 12 unbiased incremental-income auxiliary heads (`use_inc_aux`).
- **3-Stage Training + Frozen Multi-Head Calibration**:
  1. **Stage 1 (Multi-Archetype Online Distillation)**: Distilled diverse archetype specialists (`P1_no_sp`, `P2_no_bu`, `P3_no_as`) into a single unified 25-map student (`distill_0M`).
  2. **Stage 2 (`0 → 3.0B` PPO + PFSP)**: Local `0 → 600M` + A100 `600M → 3.0B` (`40,885 dec/s`, `nan=0, trunc=0, cg_fb=0`).
  3. **Stage 3 (`3.0B → 4.5B` with `CRN-RGSC 70/30`)**: 70% Turn-0 full games + 30% mid/endgame high-regret re-determinized restarts (`turn 12–30`), breaking past the standard PPO log-scaling curve.
  4. **Stage 4 (Post-hoc Frozen Multi-Head Calibration, `M0`)**: Froze 100% of policy & trunk weights (`frozen_drift = 0.0`) and calibrated `V_obs` + `BeliefNet V1` over `12.06M` frames (`max_leak = 0.0`).

---

## 3. Official Held-Out & Search Verification

### A. Official Holdout `20262000` (`5 × 5,000g = 25,000g`, `200g/map`, 0-sim Greedy, `fail=0, trunc=0`)

| Matchup (`5,000g`, all 25 maps) | Record (`W-L-T`) | Win Rate `WR ± SE (p)` | Paired `ΔVP ± SE (t, p)` | `T / EF` | Maps Won |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4.5B` vs `Arkos 1.9 Universal 600M`** | `3431-1545-24` | **`68.86% ± 0.63%`** (`1.3e-199`) | **`+11.24 ± 0.31`** (`+36.33`) | `32.11` / **`4.079`** | **`25/25`** |
| **`4.5B` vs `Arkos 2.0 3.0B`** | `2616-2346-38` | **`52.70% ± 0.62%`** (`1.45e-5`) | **`+1.60 ± 0.31`** (`+5.19`) | **`31.95`** / `3.938` | **`22/25`** |
| **`4.5B` vs `ema_600M`** | `3176-1800-24` | **`63.76% ± 0.62%`** (`4.0e-108`) | **`+7.17 ± 0.29`** (`+24.32`) | `32.13` / `4.005` | **`25/25`** |
| **`4.5B` vs `T0 P1_no_sp`** | `3269-1690-41` | **`65.79% ± 0.65%`** (`1.1e-131`) | **`+9.02 ± 0.32`** (`+28.37`) | `32.33` / `4.028` | **`25/25`** |
| **`4.5B` vs `T1 P2_no_bu`** | `3298-1668-34` | **`66.30% ± 0.63%`** (`2.4e-148`) | **`+8.49 ± 0.30`** (`+28.62`) | `32.33` / `3.990` | **`25/25`** |

### B. Zero-Leak Multi-Head Calibration (`multihead_eval_report.json`)
- **`V_obs`**: `ECE = 0.0143` (down `30.6%` vs `3.0B`'s `0.0206`), `Brier = 0.1616`, `obs_val_leak = 0.0`.
- **`BeliefFinal` (17-way, post-discard, calibrated `T = 0.80`)**: **`NLL gain = +0.3309`** (`+50%` over `3.0B`), `Top-1 = 18.08% (2.89×)`, `Top-3 = 44.88% (2.39×)`, `Top-5 = 63.07% (2.02×)`.
- **`BeliefHand` (16-way)**: `macro_auc = 0.6741`; **`S2 Uncertainty`**: `info_gap r = 0.4353`.

### C. Search Amplification (`MacroSearch v4.3-Fast`, 100g, 25 maps, Dev `20265000`, `fail=0, trunc=0`)
- **`4.5B` vs `3.0B` (`v4.3-Fast`)**: **`60W-39L-1T` (`60.5%`, `p = 0.034`)**, **`+3.77 ± 2.18 VP`** (`FastMaps +8.38 VP`, `2.6×` amplification over 0-sim `+1.45 VP`), **`EF = 4.256 vs 4.126 (+0.1295)`**.
- **Recommended Deployment Search Flags**:
  ```
  v4.3-Fast or v4.3-Titan
  --use-learned-belief --belief-final-temp 0.80 --belief-final-min-turn 10
  --belief-hand-beta 0.35 --opp-intent-beta 0.0
  ```
  *(Note: `T = 0.80` is optimal for `4.5B`; do not reuse `3.0B`'s `T = 0.50`.)*
