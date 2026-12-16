# Track #3 (`Vrank-M4`) & Track #4 (`M4-SponII → M4-Flex/Cond`) — Asset Inventory, Multi-Day Dedicated L4 / Shared A100 Execution Plan & Pre-`01:45` Backup Manifest

> **Owner**: `a100-infra`  
> **Revision**: `v2` (`2026-12-13 23:51 UTC+8`, incorporating Red-Team `#61` `P1-INF.1–3` & `#60/#62/#63` Dedicated Colab L4 Hardware Transition).  
> **Active Runtime Transition**:
> - Current shared A100 (`runtimes/arknova-a100-spec-2`) finishes `G2c` `~00:45 UTC+8`, completes final `<150 KB` local pull well before **`01:45 UTC+8`**, and is released cleanly ahead of peer `plan6a` backup (`02:42` reclaim).
> - Starting **`~02:50 UTC+8`** (contingent on 2–3 L4s launching; else clean local pause), cloud compute shifts to **1 Dedicated Colab `L4` (`24 GiB` VRAM, 100% exclusive GPU + CPU — ZERO `plan6a` sharing)**.
> **Empirical Baselines Locked**:
> - Shared A100 (`#38/#50/#51`): Track #2 **`36,273.5 dec/s`** (`130.6M/h`, `2×2048×32 ep=1`, `mb=2048`, `T=6`, `4.24 GiB`), **`~31.7k L_dec/s`** (`~114M/h` at `pool=0.50`), **`24,246.9 dec/s`** (`87.3M/h`, `ep=2,vep=1`); Track #1 `v4.2` packed `Gen4_Titan` **`22.91 s/g`** single (`1.13 GiB`) and **`46.78 s/g`** dual-search (both sides already packed in `G2b`: `100g = 1.30h`, `200g = 2.60h`, `400g = 5.20h`).
> - Dedicated L4 (`24 GiB`, `~1.6×–2.2×` wall-clock vs shared A100): Track #2 **`~16–18k dec/s`** (`58–65M/h` `ep=1` selfplay; `~50–58M/h` at `pool=0.50`; `~40–45M/h` `ep=2,vep=1`); Track #1 `v4.2` packed `Gen4_Titan` **`~38 s/g`** single (`~95 g/h`) and **`~76 s/g`** dual (`100g = 2.11h`, `200g = 4.22h`, `400g = 8.44h`).

---

## 1. Local Checkpoint & Asset Inventory (Verified Read-Only on NTFS)

Canonical NTFS archive root:  
`NTFS_RUNS = F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-rs\runs\`  
Workspace mirror root: `WS_RUNS = f:\ark nova ai\research\arknova-rs\runs\`  
Local disk headroom: **`F:\` has `30.3 GiB` free (`923.5 / 953.8 GiB` used)** — enforce a hard **`>= 10.0 GiB` free-space guardrail** on `F:\` across all future pulls!

### 1.1 Complete `M4` (10.9M, 10-Map `v18`) Ladder & Base Checkpoints — **100% Available Locally**

| Role in Track #3 / #4 | Exact Local Path | Size (MB) | SHA256 (12-hex) | Colab HTTP PUT (`32 MB` raw chunks) |
| :--- | :--- | :---: | :---: | :---: |
| **Base Anchor (`E_B`, `M4 3B`)** | `NTFS_RUNS\r2_m4_10map_3b\ema_3000M.pt` *(also `WS_RUNS\...`)* | `85.08` | `1788a797c32c` | **3 chunks** (`32+32+21.1 MB`, `chunk=1,2,-1`) |
| **Base `V_obs` (Original 2.6M fit)** | `NTFS_RUNS\r2_m4_10map_3b\ema_3000M_vobs.pt` *(also `WS_RUNS\...`)* | `60.25` | `6c2cc000b735` | **2 chunks** (`32+28.3 MB`, `chunk=1,-1`) |
| **Track #2 Dev `V_obs` (Fixed `val=420`)** | `opt_pipeline\results\track2\ema_3000M_vobs_dev.pt` | `60.25` | verified `#56` | **2 chunks** (`32+28.3 MB`, `chunk=1,-1`) |
| **Stage A2 Ladder Rung 1 (`500M`)** | `NTFS_RUNS\r2_m4_10map_1b\ema_500M.pt` | `85.08` | `0a95c5728c68` | **3 chunks** (`32 MB` raw) |
| **Stage A2 Ladder Rung 2 (`1000M`)** | `NTFS_RUNS\r2_m4_10map_1b\ema_1000M.pt` *(+ `ema_1000M_vobs.pt`, `60.25 MB`)* | `85.08` | `89dc486fd357` | **3 chunks** (`32 MB` raw) |
| **Stage A2 Ladder Rung 3 (`1500M`)** | `NTFS_RUNS\r2_m4_10map_3b\ema_1500M.pt` | `85.08` | `8233f53f49ae` | **3 chunks** (`32 MB` raw) |
| **Stage A2 Ladder Rung 4 (`2000M`)** | `NTFS_RUNS\r2_m4_10map_3b\ema_2000M.pt` | `85.08` | `15b8e1955c30` | **3 chunks** (`32 MB` raw) |
| **Stage A2 Ladder Rung 5 (`2500M`)** | `NTFS_RUNS\r2_m4_10map_3b\ema_2500M.pt` | `85.08` | `223ea28f015f` | **3 chunks** (`32 MB` raw) |
| **Extra Fine Rungs (if needed)** | `r2_m4_10map_1b\{ema_286M,ema_750M}.pt`; `WS_RUNS\r2_m4_10map_3b\ema_1650M.pt`; `r2_m4_10map_3b\{ema_2800M,ema_2900M}.pt` | `85.08` ea | — | **3 chunks** ea (`32 MB` raw) |
| **Resumable Optimizer Ckpt (`latest.pt`)** | Active run `latest.pt` (e.g. `r2_m4_10map_3b\final.pt`) | `168.40` | — | **6 chunks** (`32 MB` raw, `chunk=1..5,-1`) |

> **Ladder Readiness Verdict for Track #4 Stage A2**: Dense unbroken 10-map `M4` ladder (`286M → 500M → 750M → 1000M → 1500M → 1650M → 2000M → 2500M → 2800M → 2900M → 3000M`), identical `10.9M v18` architecture. Uploading a 4-rung Stage A2 ladder (`500M, 1000M, 2000M, 3000M` = `340 MB`) takes `~20s` via 32 MB chunked HTTP PUT and guarantees `M4-SponII` holds the **Pitfall #3 `40%–50%` WR sweet spot** at every promotion step.

### 1.2 Single-Map `M4` Specialists (`r6_m4_spec_*`), Reference Runs & Base Code Tarballs

| Asset / Directory | Status (`2026-12-13 23:50`) | Verified Size / Contents | Role |
| :--- | :---: | :--- | :--- |
| **Frozen Python Oracle (`arknova/`)** | Read-only local (`python-marine-draft-20261114\arknova\`) | **`6.74 MB`** uncompressed (`~1.5 MB` `.tar.gz`, excluding `experiments/`) | **REQUIRED** for fresh-VM cold-start (`1` HTTP chunk!) |
| **Base `arknova-rs` `c218094` Source** | Read-only local (`arknova-rs\{crates,python,Cargo.toml,Cargo.lock}`) | **`1.88 MB`** uncompressed (`crates/` `1.01 MB` + `python/` `0.87 MB` -> `~0.5 MB` `.tar.gz`; **MUST exclude** `target/`, `runs/`, `experiments/`, `wheels/`, `.git/`!) | **REQUIRED** for fresh-VM cold-start (`1` HTTP chunk!) |
| `r6_m4_spec_{map0,plan2a,plan3a,plan7a}` | **Complete (`1.0B` + `_vobs`)** | `ema_1000M.pt` (`85.08 MB`) + `ema_1000M_vobs.pt` (`60.25 MB`) each | Reference baselines (`plan2a` `W2@1w`, `plan3a` Build-II ceiling, `Vrank` transfer) |
| `r6_m4_spec_plan6a` / `plan5a` | Mainline active (`plan6a` @ `500M`) | **DO NOT TOUCH** | Owned by peer main-training conversation |
| `r4_m3v3_spon2_unlock` / `r1_m3v3_champ_3b_colab` | **Complete (`M3v3` 6.0M)** | `ema_*M.pt` (`47.60 MB` each) | Historical `Sponsors II` & `map0 3B` references |

### 1.3 Colab HTTP Transfer Rule (`get_runtime.json` — Strictly `< 50 MB` Per Request)
- Safe raw chunk ceiling: **`32 MB` raw** → `~42.7 MB` base64 JSON body (strictly `< 50 MB` HTTP limit for every chunk!).
- Use `PUT {url}/api/contents/{path}` with `X-Colab-Runtime-Proxy-Token: {token}` and `"chunk": 1, 2, ..., -1` on last piece.
- Proxy token TTL is `~1h` (`connectionInfo.expireTime`): call `get_runtime()` before every backup batch (`<= 50 min` TTL).
- Downloads (`GET {url}/files/{path}`) stream raw bytes directly with `Range` resume.

---

## 2. Multi-Day Dedicated L4 (`24 GiB`) & Shared A100 Resource & Scheduling Plan

### 2.1 Runtime Guardrails by Hardware Profile

| Parameter | **Dedicated Colab L4 (`24 GiB`) — Primary from `~02:50 UTC+8`** | Shared Colab A100 (`40 GiB`) — Fallback if A100 renewed |
| :--- | :--- | :--- |
| Co-resident jobs | **NONE (100% exclusive GPU & CPU!)** | Peer `r6_m4_spec_*` (`3.4 GiB`, `~110W`, `~2.5` loadavg) |
| VRAM ceiling (our session) | **`<= 20 GiB`** (peak workloads `1.3–6.0 GiB` -> `>18 GiB` margin!) | **`<= 28 GiB`** |
| CPU / Build threads | **`--threads 8`**, **`CARGO_BUILD_JOBS=8`** (exclusive vCPUs) | **`<= 6`** (`--threads 6`, `CARGO_BUILD_JOBS=6`) |
| Isolation & Locks | `sessionId="opt-pipeline"`, `/content/research_opt`, `/content/research_opt/pylibs`, `ARKNOVA_COOP_LOCK_DIR=/tmp/coop_locks_opt` | Identical |
| Seed Isolation | Dev/collection/eval: `20261300` / `20300000+`; **Holdout `20261209 / 20261219 / 20262000` strictly one-shot final gate!** | Identical |

### 2.2 Per-Workstream Compute, VRAM & Storage Budget (Dedicated L4 vs Shared A100)

| Stage / Workstream | Exact Workload & Grounded Rate Basis | **Dedicated L4 (`24 GiB`) Wall-Clock** | Shared A100 Wall-Clock | Peak VRAM | A100/L4 Disk | Local `F:\` Backup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T2-AB (Optional)**<br>`ab_track2_epochs.py` | 100M Arm A (`ep=1, pool=0.50`) + 100M Arm B (`ep=2,vep=1,kl=0.015`) + 600g Dev `20261300` Greedy + `V_obs` val | **`4.5 – 5.2 h`** | `2.3 – 2.6 h` | `4.5 GiB` | `1.0 GiB` | `0.35 GiB` |
| **T3-1a: `Vrank-M4` Pilot C1** (`PostLeafCollector`) | **500 games** (`~20k` paired leaves, `K_pair=4` fresh CRN + frozen `M4 3B` Greedy to `state.over`; `~95 MB` `.npz`) + offline pilot gate | **`1.7 – 2.0 h`** | `1.0 – 1.2 h` | `1.8 – 2.5 GiB` | `0.2 GiB` | `0.10 GiB` |
| **T3-1b: `Vrank-M4` Full C2** (ONLY if C1 PASS) | **+1,500 games** (`→ 2,000g / ~75–85k` pairs, sharded `250g/shard`, `~355 MB` compressed `.npz` per `#58`) | **`5.4 – 6.5 h`** | `3.2 – 3.8 h` | `1.8 – 2.5 GiB` | `0.6 GiB` | `0.36 GiB` |
| **T3-2: `Vrank-M4` Train & 6-Arm Offline Ablation** | `0.70M/1.39M` zero-init bounded residual refiner + income/potential aux + isolated `vrank_obs`, unseen-deal split (`ΔP(|V|>=0.8)<=+3%`, `v_obs_priv_leak==0.0`) | **`0.6 – 0.9 h`** | `0.3 – 0.5 h` | `4.0 – 6.0 GiB` | `0.5 GiB` | `0.25 GiB` |
| **T3-3: `Vrank-M4` Dev `20261300` Gate** | 10-map **100g** packed-vs-packed `Gen4_Titan` (`Vrank-M4` vs `M4 3B`, `46.78 s/g` A100 / `~76 s/g` L4). Go: `>= +2.0 VP (p<0.05)` | **`2.11 h`** | **`1.30 h`** | `1.3 GiB` | `< 0.1 GiB` | `< 5 MB` |
| **T3-4: `Vrank-M4` Holdout (ONLY if T3-3 PASS)** | One-shot Holdout `20261209` **200g** (`4.22h` L4 / `2.60h` A100); if PASS, `20262000` **400g** (`8.44h` L4 / `5.20h` A100) | **`4.22 h`** *(+`8.44 h`)* | **`2.60 h`** *(+`5.20 h`)* | `1.3 GiB` | `< 0.1 GiB` | `< 10 MB` |
| **T4-0: `W2@1w` Probe (`plan2a/plan6a`)** | 100 deals forced-candidate `MacroSearch v4.2` probe on `upgrade_or_worker` (`workers==1`) | **`0.8 – 1.0 h`** | `0.4 – 0.6 h` | `1.3 GiB` | `< 0.1 GiB` | `< 5 MB` |
| **T4-1: Stage A1 4-Map Pilot (`M4-SponII` Mirror)** | 4-map (`plan3a,5a,6a,8a`) dual-masked `Build II` mirror, **`350M`** dec (`300–400M`, `mb=2048`, `ep=1`, online `V_obs` + income/potential aux) | **`5.4 – 6.2 h`** | `2.3 – 3.1 h` | `4.5 GiB` | `1.0 GiB` | `0.45 GiB` |
| **T4-2: Stage A2 4-Map Ladder (`M4-SponII` vs `M4`)** | **`350M`** L_dec (`300–500M`) vs frozen `M4` ladder (`500M→1B→2B→3B`, `pool=0.50`, holding `40%–50%` WR sweet spot) | **`6.0 – 7.2 h`** | `2.6 – 4.5 h` | `4.8 GiB` | `1.2 GiB` | `0.50 GiB` |
| **T4-3: Hard Dev `20261300` Oracle Gate** | `OpeningDetEvalRunner` `{E_B, E_S}` paired-CRN (`6.6k` Greedy games `~4–6 min`) + 60g `v4.2` search sanity (`~0.8h` A100 / `~1.3h` L4). **HARD STOP if `< +1.5 VP`!** | **`1.2 – 1.5 h`** | `0.8 – 1.0 h` | `1.5 GiB` | `< 0.2 GiB` | `< 10 MB` |
| **T4-3b: Full 10-Map `E_S` Scale-Up (ONLY if T4-3 PASS)** | **`400M` A1 mirror + `400M` A2 ladder** across all 10 maps (`3.06h + 3.51h = 6.6h` A100 / `6.4h + 7.4h = 13.8h` L4) | **`13.0 – 14.5 h`** | **`6.6 h`** | `4.8 GiB` | `1.5 GiB` | `0.60 GiB` |
| **T4-4: Stage B Unification (ONLY if T4-3 PASS)** | Leak-free `K_det=16` opening dataset (`80k` Greedy games = `28.6M` decs via `OpeningDetEvalRunner`, `~0.25h` A100 / `~0.45h` L4) + `M4-Flex`/`M4-Cond` distillation & `300–500M` free PPO + Dev `20261300` 100g `v4.2` (`1.30h` A100 / `2.11h` L4) | **`9.5 – 12.5 h`** | **`5.0 – 6.5 h`** | `4.8 GiB` | `2.0 GiB` | `0.70 GiB` |
| **T4-5: Stage B Holdout (ONLY if T4-4 PASS)** | One-shot Holdout `20261209` (200g Greedy + 200g `v4.2`) + `20262000` (400g Greedy; optional `+400g v4.2`) | **`4.5 h`** *(+`8.4 h`)* | **`2.8 h`** *(+`5.2 h`)* | `1.5 GiB` | `< 0.1 GiB` | `< 10 MB` |

**Cumulative Local `F:\` Permanent Footprint (All Tracks Combined)**: **`~3.0 – 4.0 GiB`** (leaves **`~26.3 – 27.3 GiB` free on `F:\`**, strictly `>> 10.0 GiB` guardrail!).

### 2.3 Multi-Day Schedule — Dedicated L4 (`24 GiB`, Primary) vs Shared A100 (Fallback)

#### Primary Schedule: 1 Dedicated Colab `L4` (`24 GiB`, 24h Renewable Windows, `T+21h` Launch / `T+23h` Backup Cutoff)
- **Day 0 (Tonight, `23:50 → 01:45 UTC+8`, current Shared A100)**:
  - Wait for Track #1 `G2c` (`~00:45 UTC+8`) → immediately pull remaining `<150 KB` Track #1 JSONs/log (§3.2) → cleanly release `opt-pipeline` ahead of peer's `01:45` backup.
- **Day 1 (Dedicated L4 #1, `~02:50 UTC+8` — Track #3 End-to-End, **`~14.2 – 15.8h` active**)**:
  1. `T+0:00 – T+0:10`: Fresh-L4 cold-start bootstrap (§2.4).
  2. `T+0:10 – T+2:10`: **T3-1a `PostLeafCollector` C1 Pilot** (`500g`, `~20k` pairs) + offline Pilot Gate (`Root Acc >= +1.5%`, `ΔP(|V|>=0.8) <= +3%`). *(Early-stop here if C1 fails!)*
  3. `T+2:10 – T+8:30`: **T3-1b Full C2 Collection** (`+1,500g` → `~75–85k` pairs, 2h shard backups).
  4. `T+8:30 – T+9:20`: **T3-2 `Vrank-M4` Training & 6-Arm Offline Ablation** (`T3-1` gates).
  5. `T+9:20 – T+11:30`: **T3-3 Dev `20261300` 100g `Gen4_Titan` Gate** (`2.11h`; hard stop if `< +2.0 VP` or `p >= 0.05`).
  6. `T+11:30 – T+15:45`: If T3-3 PASS → **T3-4 Holdout `20261209` 200g** (`4.22h`); if T3-3 FAIL → run **T4-0 `W2@1w` probe (`0.9h`) + optional T2-AB (`4.8h`)**.
  7. `T+21:00 – T+23:00`: Final Day 1 verified pull & clean runtime handoff.
- **Day 2 (Dedicated L4 #2 — Track #4 4-Map Pilot & Hard Oracle Gate, **`~13.5 – 15.9h` active**)**:
  1. `T+0:00 – T+0:10`: Fresh-L4 cold-start + upload `M4` ladder (`ema_{500M,1000M,2000M,3000M}.pt`).
  2. `T+0:10 – T+1:05`: **T4-0 `W2@1w` Forced-Candidate Probe** (`plan2a/plan6a`, `0.9h`).
  3. `T+1:05 – T+7:05`: **T4-1 Stage A1 4-Map `M4-SponII` Mirror** (`350M`, `5.8h`, 2h `latest.pt` + milestone backups).
  4. `T+7:05 – T+13:45`: **T4-2 Stage A2 4-Map Ladder** (`350M` vs `M4` `500M→1B→2B→3B`, `6.6h`, 2h backups).
  5. `T+13:45 – T+15:15`: **T4-3 Hard Dev `20261300` Oracle Gate** (`OpeningDetEvalRunner` `6.6k` Greedy + 60g `v4.2` check, `1.4h`). **HARD GO/NO-GO (`>= +1.5 VP`) before ANY Day 3 compute!**
- **Day 3 (Dedicated L4 #3 — Contingent on Day 2 Oracle Gate PASS, **`~13.5 – 15.0h` active**)**:
  - **T4-3b Full 10-Map `E_S` Scale-Up** (`400M` A1 mirror + `400M` A2 ladder = `13.8h`, 2h backups) — OR fast 4-map Stage B proof (`~10–12h`) if user prefers validating Stage B on 4 maps before scaling to 10 maps.
- **Day 4 (Dedicated L4 #4 — Contingent on Day 3 PASS, **`~14.0 – 17.0h` active**)**:
  - **T4-4 Stage B Unification** (`M4-Flex` / `M4-Cond` + Dev `20261300`, `~10–12.5h`) → **T4-5 Holdout `20261209` 200g** (`4.5h`).

*(Shared A100 Fallback Note: If an A100 is renewed instead of L4, Day 1 compresses to Track #3 + T4-0..T4-3 = `~13.5–16.5h`, and Day 2 runs T4-3b `6.6h` + T4-4 `5.0–6.5h` + T4-5 `2.8h` = **`14.4–15.9h`**, fitting cleanly in 2 A100 days!)*

### 2.4 Fresh-VM Cold-Start Bootstrap Checklist (`~5–7 min`, Zero Pre-Installed Repos Assumed!)
A brand-new Colab L4 (or A100) VM starts **completely empty** (NO `/content/arknova-rs`, NO `/content/oracle`, NO `/ema_3000M.pt`). Execute in exact order:
1. **Create clean workspace & lock isolation**:
   - `mkdir -p /content/oracle /content/research_opt /content/research_opt/pylibs /content/research_opt_runs /tmp/coop_locks /tmp/coop_locks_opt`
   - Verify `nvidia-smi`, `python3 --version` (check `cp313`), `nproc`, `df -h`, and `PATH="/root/.cargo/bin:$PATH"`.
2. **Upload base frozen repos (1-chunk HTTP PUT each, `< 5s` total)**:
   - Pack locally & upload **Frozen Python Oracle** (`python-marine-draft-20261114/arknova/` ONLY, `6.74 MB` raw / `~1.5 MB` `.tar.gz`, excluding `experiments/`) → extract to `/content/oracle/arknova/` & verify frozen SHA256.
   - Pack locally & upload **Base `arknova-rs` `c218094`** (`crates/` `1.01 MB` + `python/` `0.87 MB` + `Cargo.toml` + `Cargo.lock`, `~0.5 MB` `.tar.gz`; **exclude** `target/`, `runs/`, `experiments/`, `wheels/`, `.git/`) → extract to `/content/research_opt/`.
   - Patch `/content/research_opt/python/gpu_lock.py` default lock to `/tmp/coop_locks/opt_session2.lock`.
3. **Stage Track #2 + Track #1 + `arknova_rs` wheel (`< 15s` if `cp313`, `~90s` fallback)**:
   - Upload & apply `stage_track2.py` + `stage_track1.py` (`--verify-only`).
   - Upload backed-up `results\track1\arknova_rs-0.1.0-cp313-cp313-manylinux_2_34_x86_64.whl` (`1.37 MB`):
     - If VM runs `Python 3.13` (`cp313`): `pip install --no-deps --target /content/research_opt/pylibs arknova_rs-*.whl` (`< 3s`)!
     - If Colab bumped Python minor version (or glibc mismatch): install rustup/maturin if absent & run `CARGO_BUILD_JOBS=8 maturin build --release -m crates/arknova-py/Cargo.toml` → `pip install --no-deps --target /content/research_opt/pylibs` (`~90s`).
   - Smoke-verify `PYTHONPATH=/content/research_opt/pylibs:/content/research_opt:/content/oracle python3 -c "import arknova_rs; print(arknova_rs.__file__, hasattr(arknova_rs, 'MacroH2HRunner'))"`.
4. **Upload base & active checkpoints (`32 MB` chunked HTTP PUT, verify SHA256)**:
   - `/ema_3000M.pt` (`85.08 MB`, 3×32 MB chunks, `sha=1788a797c32c`).
   - For Track #4 Stage A2: upload `ema_500M.pt`, `ema_1000M.pt`, `ema_2000M.pt` (`3×85.08 MB`, 9 chunks total, `~15s`).
   - If resuming across runtime renewal: upload `latest.pt` (`168.4 MB`, 6×32 MB chunks) + `metrics.jsonl` into `/content/research_opt_runs/<run>/`.
5. **Recurring 2-Hour Backup Rule (Zero Progress Loss)**:
   - Every **2 hours**: refresh `get_runtime()` token (`<= 50 min` TTL) → pull `metrics.jsonl`, logs, new `ema_*M.pt` milestones (`85 MB`), new completed `PostLeafCollector` `.npz` shards (`~45–90 MB` per 250g shard), and **overwrite** local `latest.pt` atomically (`168.4 MB` — NEVER accumulate old `latest.pt`!) → assert local `F:\` free space `>= 10.0 GiB`.
   - **Hard Renewal Cutoff**: NEVER start a `> 2h` stage after `T+21h00m`; complete final verified pull by **`T+23h00m`**.

---

## 3. Complete Pre-`2026-12-14 01:45 UTC+8` Backup Manifest

Local root: `OPT_ROOT = f:\ark nova ai\research\opt_pipeline\` (verified against live NTFS at `23:50 UTC+8`).

### 3.1 Already Verified & Backed Up Locally

| Category | Verified Local Path | Verified Size | Status |
| :--- | :--- | :---: | :---: |
| Track #1 Source & Stager | `OPT_ROOT\track1_v42\{stage_track1.py, files/...}` (20 files) | `~555 KB` | **VERIFIED LOCAL** |
| Track #2 Source & Stager | `OPT_ROOT\track2_train\{stage_track2.py, files/python/ppo/*.py}` (6 files) | `~382 KB` | **VERIFIED LOCAL** |
| Verification & A/B Suite | `OPT_ROOT\bench\{verify_track1.py, verify_track2.py, ab_track2_epochs.py}` (3 files) | `~74 KB` | **VERIFIED LOCAL** |
| Design Specs (Round 3) | `OPT_ROOT\designs\{TRACK3_VRANK_M4_SPEC.md, TRACK4_MULTI_ARCHETYPE_SPEC.md, TRACK3_4_EXECUTION_PLAN.md}` | — | **LOCAL** |
| Phase 1 Telemetry & Profiling | `OPT_ROOT\results\baseline_m4\{m4_10map_telemetry.json, profile_m4.json}` | `25.6 KB` / `3.8 KB` | **VERIFIED LOCAL** (`#56`) |
| Track #2 Logs, Summary & `V_obs` Ckpt | `OPT_ROOT\results\track2\{verify_track2_summary.json, verify_track2.log, run_status.json, vram_monitor.json, smoke_*/*, speed_*/*, ema_3000M_vobs_dev.pt}` | `60.25 MB` (`.pt`) + logs | **VERIFIED LOCAL** (`#56`) |
| Track #1 Prebuilt Wheel & Gate T1-0 | `OPT_ROOT\results\track1\{arknova_rs-0.1.0-cp313-cp313-manylinux_2_34_x86_64.whl, parity_90x10.json, track1_dev_jobs.json}` | `1.37 MB` (`.whl`) + JSONs | **VERIFIED LOCAL** (`#56`) |
| Track #1 Partial Dev Results (`G1/G2a/G2b`) | `OPT_ROOT\results\track1\track1_dev_results.json` | `25.2 KB` | **VERIFIED LOCAL (partial)** |

### 3.2 Remaining Final Pull After `G2c` Finishes (~`00:45 UTC+8`, Hard Cutoff `01:45 UTC+8`)

| Priority | A100 Source Path | Local Backup Destination (`OPT_ROOT\results\...`) | Est. Size | Verification Check |
| :---: | :--- | :--- | :---: | :--- |
| **P0** | `/content/research_opt_runs/track1_verify/track1_dev_results.json` | `results\track1\track1_dev_results.json` *(overwrite partial)* | `~35 KB` | Valid JSON; all 4 jobs (`G1, G2a, G2b, G2c`) present, `fail=0, trunc=0` |
| **P0** | `/content/research_opt_runs/track1_verify/verify_track1_summary.json` | `results\track1\verify_track1_summary.json` | `~45 KB` | Valid JSON; `parity_90x10` + `packed_speedup_gate` + all 4 jobs |
| **P0** | Track #1 complete stdout/run log (`verify_track1.log`) | `results\track1\verify_track1.log` | `~50 KB` | Non-empty complete log through `[VERIFY TRACK 1 DONE]` |

**Remaining Pre-`01:45` Download Volume**: **`< 150 KB`** (`< 2 seconds` via HTTP proxy; **`F:\` retains `~30.2 GiB` free**).

### 3.3 Explicit Non-Backup Exclusions (Do NOT Pull — Ephemeral Trash)
- `/content/research_opt/target/` (Rust build cache, multi-GB — rebuilt cleanly on renewal or bypassed via cached `1.37 MB` `.whl`).
- `/content/research_opt_runs/track2_verify/smoke_*/*.pt` and `speed_*/*.pt` (throwaway 2–7 update smoke checkpoints).
- `/content/arknova_work/r6_m4_spec_plan6a/` (owned strictly by mainline training conversation — **NEVER touch**).
