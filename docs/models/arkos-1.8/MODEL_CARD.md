# Arkos 1.8 Model Registry

> **Naming Grammar**: `Arkos 1.8 <Scope> <Scale>`
> - `1.8` = `v18` encoder generation
> - `<Scope>` = `Omni` (all 10 maps), `Map0` (M3v3 pure map0), `Map0-SP2` (Sponsors II branch), `Map{0,A,1A..8A}-Pro` (M4 single-map specialist from `Omni 3B`)
> - `<Scale>` = stage training decisions (`286M`, `300M`, `1B`, `2B`, `3B`)
> - Unified checkpoints with `V_obs = Yes` freeze all policy/encoder weights (`frozen_drift = 0.0`) so a single file serves both 0-sim Greedy and Gumbel Search.

Last updated: 2026-12-15 04:34:28 +08:00

| Official Model Name | Filename | Arch | Base Lineage | V_obs | Size | SHA256 (12) | Status & Held-Out Summary |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Arkos 1.8 Map0 286M** | `arkos_1.8_map0_286m.pt` | M3v3 (6.0M) | scratch | Yes | 33.38 MB | `528ef0f00553` | Pure map0 early milestone (286M from scratch, V_obs calibrated) |
| **Arkos 1.8 Map0 1B** | `arkos_1.8_map0_1b.pt` | M3v3 (6.0M) | Arkos 1.8 Map0 286M | Yes | 33.38 MB | `0e25cdc5d210` | Pure map0 1.00B milestone (V_obs calibrated) |
| **Arkos 1.8 Map0 3B** | `arkos_1.8_map0_3b.pt` | M3v3 (6.0M) | Arkos 1.8 Map0 1B | Yes | 33.38 MB | `1159df04e4f7` | Pure map0 3.00B benchmark champion (V_obs calibrated) |
| **Arkos 1.8 Map0-SP2 300M** | `arkos_1.8_map0_sp2_300m.pt` | M3v3 (6.0M) | scratch (SponII unlock) | Greedy | 47.6 MB | `188a60594301` | Orthogonal Sponsors II archetype (Build II=0%, SponII=100%, 46.0%/-1.24 VP vs equal-budget 286M) |
| **Arkos 1.8 Omni 1B** | `arkos_1.8_omni_1b.pt` | M4 (10.9M) | scratch (10-map mirror) | Yes | 60.25 MB | `ad9746bf6534` | 10-map generalist 1.00B milestone (V_obs calibrated) |
| **Arkos 1.8 Omni 2B** | `arkos_1.8_omni_2b.pt` | M4 (10.9M) | Arkos 1.8 Omni 1B | Greedy | 85.08 MB | `15b8e1955c30` | 10-map generalist 2.00B milestone (Greedy EMA) |
| **Arkos 1.8 Omni 3B** | `arkos_1.8_omni_3b.pt` | M4 (10.9M) | Arkos 1.8 Omni 2B | Yes | 60.25 MB | `6c2cc000b735` | 10-map generalist 3.00B base (91.0%/+34.05 VP vs Map0 3B on 10 maps; V_obs ECE=1.49%) |
| **Arkos 1.8 Map0-Pro 1B** | `arkos_1.8_map0_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `8c5478b86563` | Mirror vs Omni 3B: 61.0% (+5.78 VP, EF=4.14); Asym: 85.0% (+26.16 VP, EF=4.33) (seed=20262000, 200g) |
| **Arkos 1.8 MapA-Pro 1B** | `arkos_1.8_mapa_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `7dae84f028ee` | Mirror vs Omni 3B: 68.0% (+9.46 VP, EF=4.51); Asym: 96.5% (+41.02 VP, EF=4.62) (seed=20262000, 200g) |
| **Arkos 1.8 Map1A-Pro 1B** | `arkos_1.8_map1a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `97bf43ae5d39` | Mirror vs Omni 3B: 63.0% (+7.62 VP, EF=3.95); Asym: 45.2% (-0.40 VP, EF=3.82) (seed=20262000, 200g) |
| **Arkos 1.8 Map2A-Pro 1B** | `arkos_1.8_map2a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `2db9141a9a7c` | Mirror vs Omni 3B: 62.0% (+6.80 VP, EF=4.13); Asym: 58.0% (+6.16 VP, EF=4.04) (seed=20262000, 200g) |
| **Arkos 1.8 Map3A-Pro 1B** | `arkos_1.8_map3a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `3e22157ffa5c` | Mirror vs Omni 3B: 63.2% (+5.28 VP, EF=4.00); Asym: 62.2% (+6.38 VP, EF=4.04) (seed=20262000, 200g) |
| **Arkos 1.8 Map4A-Pro 1B** | `arkos_1.8_map4a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `02a96d837b75` | Mirror vs Omni 3B: 57.8% (+3.50 VP, EF=4.06); Asym: 54.2% (+4.89 VP, EF=3.97) (seed=20262000, 200g) |
| **Arkos 1.8 Map5A-Pro 1B** | `arkos_1.8_map5a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `b929c775e052` | Mirror vs Omni 3B: 59.2% (+5.24 VP, EF=3.94); Asym: 51.2% (+1.36 VP, EF=3.93) (seed=20262000, 200g) |
| **Arkos 1.8 Map6A-Pro 1B** | `arkos_1.8_map6a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `a49eb62e1cad` | Mirror vs Omni 3B: 58.0% (+4.93 VP, EF=3.82); Asym: 50.0% (-1.52 VP, EF=3.78) (seed=20262000, 200g) |
| **Arkos 1.8 Map7A-Pro 1B** | `arkos_1.8_map7a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `3a077940cda6` | Mirror vs Omni 3B: 64.5% (+7.32 VP, EF=4.04); Asym: 66.2% (+7.60 VP, EF=4.04) (seed=20262000, 200g) |
| **Arkos 1.8 Map8A-Pro 1B** | `arkos_1.8_map8a_pro_1b.pt` | M4 (10.9M) | Arkos 1.8 Omni 3B | Yes | 60.25 MB | `81a7bb47194a` | Mirror vs Omni 3B: 59.8% (+7.08 VP, EF=3.76); Asym: 55.8% (-1.50 VP, EF=3.74) (seed=20262000, 200g) |
