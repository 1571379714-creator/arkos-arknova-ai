# Arkos — High-Performance Rust + PyTorch RL & Search Engine for Ark Nova

**English** | [中文说明（重点：Arkos 1.8 / 1.9 Universal）](README_ZH.md)

**Arkos** is a research and engineering project building superhuman AI agents for **Ark Nova** (Base + Marine Worlds, 2P–4P, all 25 zoo maps), powered by a bit-exact Rust game engine (`arknova-rs`, 0.0-diff parity against the Python rules oracle), large-scale bf16 PPO self-play (`Arkos 1.8` / `1.9 Universal` / `2.0`), and zero-leak public-information determinization search (`MacroSearch v4.3` / `v4.3-MP`).

> **Live Playable Demo (Pure-Static GitHub Pages · Offline WASM)**: https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(Zero backend, zero weight download, remote multiplayer removed — full 25-map Base + Marine Worlds rules & built-in Go WASM heuristic AI run 100% locally in your browser. For full local Arkos 1.8 / 1.9 Universal × MacroSearch v4.3-MP neural AI UI, see [web-18793/](web-18793/).)*

> **Milestone Weights (`.pt`)**: Model checkpoints are hosted cleanly via **GitHub Releases** (keeping this Git repository lightweight and fast to clone). See the Releases section below.

---

## Key Milestones & Verified Results

All evaluations use paired deals, strict zero-leak (`V_obs` private-feature leak = `0.0`), `fail = 0, trunc = 0`, and report both win rate (`WR`), paired VP margin (`ΔVP`), average player turns (`T`), and scoring efficiency **`EF = (VP + 114) / T`**.

### 1. `Arkos 1.8` (2P Marine Draft, 10 Maps — 17/17 Completed)
- **Universal 10-map base (`M4 10.9M`)**: `arkos_1.8_omni_3b.pt` (`3.0B` decisions, `10` Tour/Base maps).
- **10 single-map specialists (`1.0B` each)**: `arkos_1.8_map{0,a,1a..8a}_pro_1b.pt` — every specialist beats `Omni 3B` in 0-sim mirror by `+4.32 ~ +8.01 VP` (`p < 1e-12`).
- **Full 100,000-game cross-map tournament matrix** & model cards in [`docs/models/arkos-1.8/MODEL_CARD.md`](docs/models/arkos-1.8/MODEL_CARD.md).

### 2. `Arkos 1.9 Universal 600M` (2P / 3P / 4P × Base & Marine × 25 Maps — Deployed)
- **Architecture**: `18.73M` params (`v18`, `max_seats=4`, lossless 2P→4P surgical graft + multi-seat mixed-rank zero-sum PPO + post-hoc zero-leak `V_obs` calibration).
- **Held-out (`seed=20261209`, 0-sim Greedy, 264g vs `1.6 Universal`)**: **`86.5%–100.0%` 1st-place WR**, `+35.1 ~ +66.3 VP`, `EF = 3.82–4.24` across 2P/3P/4P Base & Marine.
- **2P vs `1.8 Omni 3B` (150g)**: `exp7` **`67.0% (+8.3 VP)`**, `Base 25m` **`63.0% (+11.6 VP)`**, `10m` `48.0% (-1.6 VP)`.
- Combined with **`MacroSearch v4.3-MP`**: beats 0-sim Greedy `100% (EF 4.56)` in 2P, `72.2% (EF 4.55)` in 3P, and `58.3% (EF 4.34)` in 4P.

### 3. `MacroSearch v4.3` & `v4.3-MP` (Zero-Leak Public-Info Determinization Search)
- 3-stage Paired-CRN Student-t race (`K = 24 → 64 → 128`) with **Public-Info v2** (0-bit hidden-state leak verified by Rust 6-zone×4-phase unit tests), **Zero-Copy Packed-Obs**, native **`torch.cuda.CUDAGraph()`** (`>1.5M` hits / `0` fallbacks), **Soft-Rao-Blackwell (`T1-2`)**, and **`piKL`-Boltzmann opponent softening (`T1-4`)**.
- **Held-out `20261209` (`100g`)**: beats `v4.1 (Gen4_Titan)` **`54.0% WR`** (`68.4%` in close games `|VP| ≤ 5`) while running **`~2.07×` faster**.

### 4. `Arkos 2.0` (`M5-Large v2`, `43.96M` Params, Unified 25-Map — Active Research)
- Full 25-map Rust engine (`v19` 17-family map features + `family_balanced` sampler), `CrossEntityBridge`, 50/50 Shared + 4-Expert Upstream Policy MoE, 12 unbiased incremental-income auxiliary heads (`use_inc_aux`), cross-architecture external sparring (`e93867f`), and per-episode `Build II` skill injection (`a7c456e`).
- Trained to **`2.15B` decisions** (`27.8k dec/s` on A100 bf16): `2.00B` beats `1.50B` by **`61.5%–68.6% (+8.7 ~ +13.4 VP)`** across all 25 maps and reaches parity with `1.8 Omni 3B` on the 7 expansion maps (`44.3% / -0.63 VP, p = 0.83, EF 3.610 vs 3.628`).
- Ongoing **`arkos20-v3-wip`** branch tracks the next-generation architecture & training refinements from the red-team audit.

---

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | Main Rust 25-map game engine + PyO3 bindings + PyTorch PPO training suite (`arkos20-25map @ a7c456e`; see branch `arkos20-v3-wip` for latest in-progress `v3` work) |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal` (2P/3P/4P × Base/Marine × 25-map) engine & multi-seat PPO trainer (`arkos19-universal @ dd34911`) |
| [`macro-search/v43/`](macro-search/v43/) | `MacroSearch v4.3` (2P) Rust + Python zero-leak determinization search engine |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP` (2P–4P Universal) search engine & verification scripts |
| [`research/opt_pipeline/`](research/opt_pipeline/) | Joint training–search research tracks (`T1–T4`, `v4.2/v4.3`, `Free5`, `V-rank`, `arkos19_v43_mp`) & design notes |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | Frozen Python Marine Worlds rules engine & JSON definitions (0-diff Rust parity ground truth) |
| [`arkos_bot_api/`](arkos_bot_api/) | Cross-platform External Bot SDK (HTTP REST, UCI/GTP `--stdio` JSONL, paired mirror Arena `match_runner`, CLI play, zero-leak observation sanitizer & GitHub Releases auto-downloader) |
| [`scripts/play_local.py`](scripts/play_local.py) | Cross-platform one-command local Web UI launcher (Linux / macOS / Windows, CUDA / ROCm / CPU, `127.0.0.1` only) |
| [`web-18793/`](web-18793/) | Local-only Web UI (SvelteKit + Go + portable Python/Rust neural workers for `Arkos 1.8` & `1.9 Universal`, remote multiplayer removed) |
| [`web-wasm/`](web-wasm/) | Static GitHub Pages pure-Go WASM offline web build |
| [`benchmarks/`](benchmarks/) | Verified held-out eval JSONs, calibration matrices, `Arkos 2.0` training config & `metrics.jsonl` |
| [`docs/`](docs/) | Architecture roadmaps, `ARKOS_2_0_DESIGN_IDEAS.md`, handoff reports (`V1–V4`), model cards, and hardware cooperation protocol |

---

## Play Locally with `Arkos 1.8` / `1.9 Universal` (Linux / macOS / Windows)

Both **`Arkos 1.9 Universal` (2P–4P, all 25 maps, Base + Marine)** and **`Arkos 1.8` (2P Marine Draft 10-map specialists)** share **one** compiled Rust PyO3 module (`macro-search/v43-mp`) and auto-download verified `.pt` weights from GitHub Releases.

### Option A — Full Local Web UI (One Command, `127.0.0.1` only)
Requires Python 3.10+ (`torch`, `numpy`), Rust (`cargo`), Go 1.22+, and Node 18+ (for `--build` on first run):
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# Auto-downloads Arkos 1.9 Universal (verified SHA256), builds Rust/Go/Web UI, opens http://127.0.0.1:18793/play
python scripts/play_local.py --model 1.9-universal --also-18 --device auto --build
```
*(No GPU? Pass `--device cpu` — works natively on Linux, macOS, and Windows with zero WSL or ROCm setup.)*

### Option B — Lightweight CLI Play (No Go / No Node Needed)
```bash
cd macro-search/v43-mp && cargo build --release -p arknova-py
mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll pylibs\arknova_rs.pyd
cd ../..

# Human (seat 0) vs Arkos 1.9 Universal (seat 1) in terminal, or --mode ai-vs-ai
python -m arkos_bot_api.cli_play --model 1.9-universal --preset medium --ruleset marine --draft --maps map0,plana
```

---

## Cross-Engine AI Battles (`arkos_bot_api` — e.g., `collinfeng/ark-nova-ai` or Any Third-Party Bot)

Any external Ark Nova AI (Python, Rust, Go, C++, Node) can play fair **paired mirror matches** (`WR`, `ΔVP ± SE`, `T`, `EF = (VP + 114) / T`, strictly zero-leak public + own-hand JSON observations) against `Arkos 1.8` or `Arkos 1.9 Universal`:

### Mode 1 — Plug Your Bot into Arkos's Paired Mirror Arena (Easiest)
Expose one HTTP endpoint `POST /choose_action` (see copy-paste template [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py)), then run:
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 1.9-universal --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --draft --maps map0,plana
```

### Mode 2 — Call Arkos from Your Own Match Harness (HTTP REST or UCI/GTP `--stdio`)
```bash
# Start Arkos HTTP server (GET /health, POST /sessions, POST /sessions/{id}/act, POST /act_from_history)
python -m arkos_bot_api.server --model 1.9-universal --preset high --port 18800

# Or spawn language-agnostic JSON-Lines subprocess (UCI/GTP style)
python -m arkos_bot_api.server --stdio --model 1.8-omni-3b --preset high
```
Full JSON protocol specification, zero-leak guarantees, and action-key format: **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**.

---

## Branches

- **`main`**: Clean, verified snapshot of all completed engines (`Arkos 1.8`, `Arkos 1.9 Universal`, `Arkos 2.0 @ a7c456e`, `MacroSearch v4.3 / v4.3-MP`, frozen Oracle, `arkos_bot_api`, portable `web-18793`, docs, and benchmarks).
- **`arkos20-v3-wip`**: Latest in-progress `Arkos 2.0 v3` engine & PPO development snapshot (`2026-12-16 17:08`).

---

## Releases (Model Checkpoints)

Pre-trained milestone weights are published as GitHub Release assets:
- **`arkos-1.8`**: Core `Arkos 1.8` models (`arkos_1.8_omni_3b.pt`, `arkos_1.8_map0_3b.pt`, `arkos_1.8_map0_pro_1b.pt`, `arkos_1.8_mapa_pro_1b.pt`, plus `MODEL_CARD.md` & `MANIFEST.json`).
- **`arkos-1.9-universal`**: Deployed `arkos_1.9_universal_600m.pt` (`71.5 MB`, `V_obs` zero-leak verified) + `SHA256SUMS.txt` & held-out reports.
- **`arkos-2.0-preview-2.15b`**: `Arkos 2.0 (M5-Large v2)` bf16 EMA milestones (`ema_2000M_bf16.pt`, `ema_2150M_bf16.pt`) + `eval_2000M_verified.json` & `config.json`.

---

## Quick Build (Rust + PyO3)

```bash
cd macro-search/v43-mp
cargo build --release -p arknova-py
# Copy compiled cdylib (check $CARGO_TARGET_DIR if set):
mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so
```

See [`docs/MAIN_TRAINING_HANDOFF_V4.md`](docs/MAIN_TRAINING_HANDOFF_V4.md) and [`docs/ARKOS_2_0_DESIGN_IDEAS.md`](docs/ARKOS_2_0_DESIGN_IDEAS.md) for full training, evaluation, and search recipes.

---

## Acknowledgements & Asset Attribution
- Reference card artwork, game icons, and UI material atlases used in the Web UI are credited to [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) ([Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)). See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [third-party/](third-party/) for full manifests and notices.
