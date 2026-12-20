# Arkos — High-Performance Rust + PyTorch RL & Search Engine for Ark Nova

### 《方舟动物园》（Ark Nova）高性能 Rust + PyTorch 强化学习与零泄漏搜索系统

<p align="center">
  <strong><a href="#zh">简体中文</a></strong> ·
  <strong><a href="#en">English</a></strong> ·
  <a href="https://1571379714-creator.github.io/arkos-arknova-ai/">在线试玩 / Live Demo (WASM)</a> ·
  <a href="https://github.com/1571379714-creator/arkos-arknova-ai/releases">模型权重 / Releases</a> ·
  <a href="arkos_bot_api/PROTOCOL.md">对战协议 / Bot API</a> ·
  <a href="README_ZH.md">中文完整评测详版</a>
</p>

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，覆盖基础版 Base 与海洋世界扩展 Marine Worlds、**2P–4P 全人数**、**全 25 张地图**）的高性能 AI 研究与工程系统，集成位级一致的 Rust 规则引擎（`arknova-rs`，与冻结 Python 规则基准严格 `0.0-diff` Parity）、大规模 `bf16` PPO 自博弈模型家族（`Arkos 1.8` / `1.9 Universal` / `2.0`），以及严格零信息泄漏的公共信息决定化搜索器（`MacroSearch v4.3` / `v4.3-MP`）。

**Arkos** is a research and engineering project building superhuman AI agents for **Ark Nova** (Base + Marine Worlds, **2P–4P**, **all 25 zoo maps**), powered by a bit-exact Rust game engine (`arknova-rs`, `0.0-diff` parity against the frozen Python rules oracle), large-scale `bf16` PPO self-play (`Arkos 1.8` / `1.9 Universal` / `2.0`), and zero-leak public-information determinization search (`MacroSearch v4.3` / `v4.3-MP`).

> **在线试玩 / Live Playable Demo（纯静态 GitHub Pages · 离线 WASM / Pure-Static Offline WASM）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> - **中文**：零后端、免下载权重、已移除联机模块——全 25 图基础/海洋规则与内置 Go WASM 启发式 AI 100% 本地浏览器运行；如需本地满血 `Arkos 1.8 / 1.9 Universal × MacroSearch v4.3-MP` 神经网络图形界面，见 [`web-18793/`](web-18793/) 与 [`scripts/play_local.py`](scripts/play_local.py)。  
> - **English**: Zero backend, zero weight download, remote multiplayer removed — full 25-map Base + Marine Worlds rules & built-in Go WASM heuristic AI run 100% locally in your browser. For the full local `Arkos 1.8 / 1.9 Universal × MacroSearch v4.3-MP` neural AI Web UI, see [`web-18793/`](web-18793/) and [`scripts/play_local.py`](scripts/play_local.py).

> **预训练模型权重 / Milestone Weights (`.pt`)**：所有里程碑模型权重均托管于 **[GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)**（保持 Git 仓库轻量、克隆迅速）。  
> All milestone checkpoints are hosted cleanly via **[GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)** to keep this repository lightweight and fast to clone.

---

<a id="zh"></a>
## 简体中文

> [切换至 English ↓](#en) · [查看 `Arkos 1.8 / 1.9` 全量 17 模型与 8 模式中文详表 (`README_ZH.md`)](README_ZH.md)

### 核心里程碑与留出集验证战绩

所有验收评测均采用严格配对发牌（paired deals）、严格零暗信息泄漏（`V_obs` 暗信息泄漏 = `0.0`）、`fail = 0, trunc = 0`，并统一报告胜率（`WR`）、配对净胜分（`ΔVP`）、平均单人回合数（`T`）及得分效率 **`EF = (VP + 114) / T`**。

#### 1. `Arkos 1.8`（2P 海洋轮抽 10 图旗舰家族 · 17/17 全部结项）
- **10 图通用主力底座（`M4 10.9M`）**：`arkos_1.8_omni_3b.pt`（`3.0B` 决策，覆盖 10 张巡回赛/基础地图，10 图胜 `Map0 3B` **`91.0% / +34.05 VP`**）。
- **10 个单图专精冠军（每图 `1.0B`）**：`arkos_1.8_map{0,a,1a..8a}_pro_1b.pt`——每个专精模型在 0-sim 镜像局均以 **`+4.32 ~ +8.01 VP`（`p < 1e-12`）**击败 `Omni 3B`。
- **完整 100,000 局跨图天梯矩阵**与全部 17 模型注册卡见 [`docs/models/arkos-1.8/MODEL_CARD.md`](docs/models/arkos-1.8/MODEL_CARD.md)（中文总表见 [`README_ZH.md`](README_ZH.md)）。

#### 2. `Arkos 1.9 Universal 600M`（2P / 3P / 4P × 基础版 & 海洋世界 × 全 25 图 · 现役部署推荐）
- **架构与技术**：`18.73M` 参数（`v18`, `max_seats = 4`），由 `1.8 Omni 3B` 经 2P→4P 无损外科嫁接 + 多座位混合排名零和 PPO + 后置严格零泄漏 `V_obs` 校准（`frozen_drift = 0.0`, `v_obs_priv_leak = 0.0`）训练而成。
- **留出集对阵 `1.6 Universal`（`seed=20261209`, 0-sim Greedy, 8 套模式共 264 局）**：跨 2P/3P/4P 基础版与海洋世界实现 **`86.5%–100.0%`** 首名胜率、**`+35.1 ~ +66.3 VP`**、`EF = 3.82–4.24`。
- **2P 对阵 `1.8 Omni 3B`（共 150 局）**：新扩 7 图 **`67.0% (+8.34 VP)`**，全 25 图基础版 **`63.0% (+11.58 VP)`**，老 10 图 `48.0% (-1.64 VP)`（基本打平 3B 十图底座）。
- **叠加 `MacroSearch v4.3-MP`（对阵 0-sim Greedy）**：2P **`100.0% (EF 4.56)`**、3P **`72.2% (EF 4.55)`**、4P **`58.3% (EF 4.34)`**。

#### 3. `MacroSearch v4.3` 与 `v4.3-MP`（零泄漏公共信息决定化搜索器）
- 三阶段 Paired-CRN Student-t 统计赛跑（`K = 24 → 64 → 128`），搭配 **Public-Info v2**（经 Rust 6-zone × 4-phase 单元测试验证 0-bit 隐藏信息泄漏）、**Zero-Copy `Packed-Obs`**、原生 **`torch.cuda.CUDAGraph()`**（累计 `> 1.5M` 命中 / `0` 回退）、**Soft-Rao-Blackwell (`T1-2`)** 与 **`piKL`-Boltzmann 对手软化 (`T1-4`)**。
- **留出集 `20261209`（`100g`）**：直胜前代冠军 `v4.1 (Gen4_Titan)` **`54.0% WR`**（胶着局 `|VP| ≤ 5` 胜率 **`68.4%`**），同时综合运行提速 **`~2.07×`**。

#### 4. `Arkos 2.0`（`M5-Large v2`, `43.96M` 参数，统一 25 图 · 持续研究中）
- 全 25 图 Rust 引擎（`v19` 17 家族地图特征 + `family_balanced` 采样器）、`CrossEntityBridge`、50/50 共享 + 4 专家上游 `Policy MoE`、12 个无偏持续收益辅助头（`use_inc_aux`）、跨架构外部对练（`e93867f`）与单局级 `Build II` 技能注入（`a7c456e`）。
- 已训练至 **`2.15B` 决策**（A100 `bf16` 达 `27.8k dec/s`）：`2.00B` 全 25 图胜 `1.50B` **`61.5%–68.6% (+8.7 ~ +13.4 VP)`**，新扩 7 图追平 `1.8 Omni 3B`（`44.3% / -0.63 VP, p = 0.83, EF 3.610 vs 3.628`）。
- 分支 **`arkos20-v3-wip`** 持续跟踪红队审计后的下一代架构与训练配方迭代。

---

### 仓库目录结构

| 目录 / 文件 | 内容说明 |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | 主线 Rust 25 图游戏引擎 + PyO3 绑定 + PyTorch PPO 训练套件（`arkos20-25map @ a7c456e`；最新 `v3` 开发见 `arkos20-v3-wip` 分支） |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal`（2P/3P/4P × 基础/海洋 × 25 图）引擎与多座位 PPO 训练器（`arkos19-universal @ dd34911`） |
| [`macro-search/v43/`](macro-search/v43/) | `MacroSearch v4.3`（2P）Rust + Python 零泄漏决定化搜索器 |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP`（2P–4P 通用）搜索器与验证脚本 |
| [`research/opt_pipeline/`](research/opt_pipeline/) | 训练–搜索协同研究实验（`T1–T4`、`v4.2/v4.3`、`Free5`、`V-rank`、`arkos19_v43_mp`）与设计文档 |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | 冻结 Python 海洋世界规则引擎与 JSON 定义（0-diff Rust Parity 真值基准） |
| [`arkos_bot_api/`](arkos_bot_api/) | 跨平台外部对战 SDK（HTTP REST、UCI/GTP `--stdio` JSONL、配对镜像裁判 `match_runner`、终端人机 `cli_play`、零泄漏观测清洗与 Releases 自动下载校验） |
| [`scripts/play_local.py`](scripts/play_local.py) | 跨平台一键本地 Web UI 启动器（Linux / macOS / Windows，CUDA / ROCm / CPU，仅监听 `127.0.0.1`） |
| [`web-18793/`](web-18793/) | 纯本地版 Web UI（SvelteKit + Go + 可移植 Python/Rust 神经网络 Worker，驱动 `Arkos 1.8` 与 `1.9 Universal`，已去联机） |
| [`web-wasm/`](web-wasm/) | GitHub Pages 纯 Go WASM 离线网页版源码 |
| [`benchmarks/`](benchmarks/) | 留出集评测 JSON、校准矩阵、`Arkos 2.0` 训练配置与 `metrics.jsonl` |
| [`docs/`](docs/) | 架构路线图、`ARKOS_2_0_DESIGN_IDEAS.md`、各代交接报告（`V1–V4`）、Model Cards 与硬件协作规范 |

---

### 本地游玩 `Arkos 1.8` / `1.9 Universal`（Linux / macOS / Windows）

**`Arkos 1.9 Universal`（2P–4P、全 25 图、基础 + 海洋）**与 **`Arkos 1.8`（2P 海洋轮抽 10 图专精）**共用**同一份**编译好的 Rust PyO3 扩展（`macro-search/v43-mp`），并自动从 GitHub Releases 下载与 SHA256 校验 `.pt` 模型权重。

#### 方式 A：一键启动完整本地 Web UI（仅监听 `127.0.0.1`）
需要 Python 3.10+（`torch`, `numpy`），首次使用 `--build` 自动编译需要 Rust (`cargo`)、Go 1.22+ 和 Node 18+：
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动下载并校验 Arkos 1.9 Universal (SHA256)，编译 Rust/Go/Web UI，打开 http://127.0.0.1:18793/play
python scripts/play_local.py --model 1.9-universal --also-18 --device auto --build
```
*（无独立显卡？传入 `--device cpu` 即可在 Linux、macOS 和 Windows 原生运行，无需配置 WSL 或 ROCm。）*

#### 方式 B：极简终端人机 / AI 对战（免 Go、免 Node）
```bash
cd macro-search/v43-mp && cargo build --release -p arknova-py
mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll pylibs\arknova_rs.pyd
cd ../..

# 终端人机（0 号位人类 vs 1 号位 Arkos 1.9 Universal），或加 --mode ai-vs-ai
python -m arkos_bot_api.cli_play --model 1.9-universal --preset medium --ruleset marine --draft --maps map0,plana
```

---

### 跨引擎 AI 对战（`arkos_bot_api` —— 兼容 `collinfeng/ark-nova-ai` 及任意第三方 Bot）

任何外部《方舟动物园》AI（Python / Rust / Go / C++ / Node）均可与 `Arkos 1.8` 或 `Arkos 1.9 Universal` 进行公平**配对镜像赛**（自动统计 `WR`、`ΔVP ± SE`、`T`、`EF = (VP + 114) / T`，严格零泄漏公开信息 + 本方手牌 JSON 观测）：

#### 模式 1：把外部 Bot 接入 Arkos 配对镜像裁判机（最简单）
只需暴露一个 `POST /choose_action` HTTP 接口（可直接复用模板 [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py)），然后运行：
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 1.9-universal --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --draft --maps map0,plana
```

#### 模式 2：在外部对战框架中调用 Arkos（HTTP REST 或 UCI/GTP `--stdio`）
```bash
# 启动 Arkos HTTP 服务（GET /health, POST /sessions, POST /sessions/{id}/act, POST /act_from_history）
python -m arkos_bot_api.server --model 1.9-universal --preset high --port 18800

# 或启动语言无关的 JSON-Lines 子进程（类 UCI/GTP 协议）
python -m arkos_bot_api.server --stdio --model 1.8-omni-3b --preset high
```
完整 JSON 协议规范、零泄漏保证与动作 Key 格式详见：**[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**。

---

### 分支、Releases 与快速编译

- **分支说明**：
  - **`main`**：所有已完结引擎的干净验证快照（`Arkos 1.8`、`Arkos 1.9 Universal`、`Arkos 2.0 @ a7c456e`、`MacroSearch v4.3 / v4.3-MP`、冻结 Oracle、`arkos_bot_api`、可移植 `web-18793`、文档与评测集）。
  - **`arkos20-v3-wip`**：`Arkos 2.0 v3` 引擎与 PPO 最新在研开发快照（`2026-12-16 17:08`）。
- **GitHub Releases（模型权重下载）**：
  - **[`arkos-1.9-universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)**（**Latest 推荐**）：现役部署模型 `arkos_1.9_universal_600m.pt`（`71.5 MB`，`V_obs` 零泄漏已验）+ `SHA256SUMS.txt` 与留出集报告。
  - **[`arkos-1.8`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.8)**：核心 `Arkos 1.8` 权重（`arkos_1.8_omni_3b.pt`、`arkos_1.8_map0_3b.pt`、`arkos_1.8_map0_pro_1b.pt`、`arkos_1.8_mapa_pro_1b.pt` + `MODEL_CARD.md` & `MANIFEST.json`）。
  - **[`arkos-2.0-preview-2.15b`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0-preview-2.15b)**（Pre-release）：`Arkos 2.0 (M5-Large v2)` bf16 EMA 里程碑（`ema_2000M_bf16.pt`、`ema_2150M_bf16.pt`）+ `eval_2000M_verified.json` 与 `config.json`。
- **快速编译（Rust + PyO3）**：
  ```bash
  cd macro-search/v43-mp
  cargo build --release -p arknova-py
  # 复制编译出的动态库（如设置了 $CARGO_TARGET_DIR 请从对应目录复制）：
  mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so
  ```
  完整训练、评测与搜索复现方案请参阅 [`docs/MAIN_TRAINING_HANDOFF_V4.md`](docs/MAIN_TRAINING_HANDOFF_V4.md) 与 [`docs/ARKOS_2_0_DESIGN_IDEAS.md`](docs/ARKOS_2_0_DESIGN_IDEAS.md)。

### 致谢与素材署名
- Web UI 所使用的参考卡面、游戏图标与界面素材图集致谢 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（[Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)）。完整素材清单与许可声明见 [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) 与 [`third-party/`](third-party/)。

---

<a id="en"></a>
## English

> [Switch to 简体中文 ↑](#zh) · [Full Chinese Benchmark Edition (`README_ZH.md`)](README_ZH.md)

### Key Milestones & Verified Results

All evaluations use paired deals, strict zero-leak (`V_obs` private-feature leak = `0.0`), `fail = 0, trunc = 0`, and report win rate (`WR`), paired VP margin (`ΔVP`), average player turns (`T`), and scoring efficiency **`EF = (VP + 114) / T`**.

#### 1. `Arkos 1.8` (2P Marine Draft, 10 Maps — 17/17 Completed)
- **Universal 10-map base (`M4 10.9M`)**: `arkos_1.8_omni_3b.pt` (`3.0B` decisions, `10` Tour/Base maps; beats `Map0 3B` by **`91.0% / +34.05 VP`** across 10 maps).
- **10 single-map specialists (`1.0B` each)**: `arkos_1.8_map{0,a,1a..8a}_pro_1b.pt` — every specialist beats `Omni 3B` in 0-sim mirror by **`+4.32 ~ +8.01 VP`** (`p < 1e-12`).
- **Full 100,000-game cross-map tournament matrix** & model cards in [`docs/models/arkos-1.8/MODEL_CARD.md`](docs/models/arkos-1.8/MODEL_CARD.md).

#### 2. `Arkos 1.9 Universal 600M` (2P / 3P / 4P × Base & Marine × 25 Maps — Deployed)
- **Architecture**: `18.73M` params (`v18`, `max_seats = 4`, lossless 2P→4P surgical graft + multi-seat mixed-rank zero-sum PPO + post-hoc zero-leak `V_obs` calibration).
- **Held-out (`seed=20261209`, 0-sim Greedy, 264g vs `1.6 Universal`)**: **`86.5%–100.0%` 1st-place WR**, **`+35.1 ~ +66.3 VP`**, `EF = 3.82–4.24` across 2P/3P/4P Base & Marine.
- **2P vs `1.8 Omni 3B` (150g)**: `exp7` **`67.0% (+8.34 VP)`**, `Base 25m` **`63.0% (+11.58 VP)`**, `10m` `48.0% (-1.64 VP)`.
- **Combined with `MacroSearch v4.3-MP`**: beats 0-sim Greedy **`100.0% (EF 4.56)`** in 2P, **`72.2% (EF 4.55)`** in 3P, and **`58.3% (EF 4.34)`** in 4P.

#### 3. `MacroSearch v4.3` & `v4.3-MP` (Zero-Leak Public-Info Determinization Search)
- 3-stage Paired-CRN Student-t race (`K = 24 → 64 → 128`) with **Public-Info v2** (0-bit hidden-state leak verified by Rust 6-zone × 4-phase unit tests), **Zero-Copy Packed-Obs**, native **`torch.cuda.CUDAGraph()`** (`>1.5M` hits / `0` fallbacks), **Soft-Rao-Blackwell (`T1-2`)**, and **`piKL`-Boltzmann opponent softening (`T1-4`)**.
- **Held-out `20261209` (`100g`)**: beats `v4.1 (Gen4_Titan)` **`54.0% WR`** (`68.4%` in close games `|VP| ≤ 5`) while running **`~2.07×` faster**.

#### 4. `Arkos 2.0` (`M5-Large v2`, `43.96M` Params, Unified 25-Map — Active Research)
- Full 25-map Rust engine (`v19` 17-family map features + `family_balanced` sampler), `CrossEntityBridge`, 50/50 Shared + 4-Expert Upstream Policy MoE, 12 unbiased incremental-income auxiliary heads (`use_inc_aux`), cross-architecture external sparring (`e93867f`), and per-episode `Build II` skill injection (`a7c456e`).
- Trained to **`2.15B` decisions** (`27.8k dec/s` on A100 bf16): `2.00B` beats `1.50B` by **`61.5%–68.6% (+8.7 ~ +13.4 VP)`** across all 25 maps and reaches parity with `1.8 Omni 3B` on the 7 expansion maps (`44.3% / -0.63 VP, p = 0.83, EF 3.610 vs 3.628`).
- Ongoing **`arkos20-v3-wip`** branch tracks the next-generation architecture & training refinements from the red-team audit.

---

### Repository Layout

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

### Play Locally with `Arkos 1.8` / `1.9 Universal` (Linux / macOS / Windows)

Both **`Arkos 1.9 Universal` (2P–4P, all 25 maps, Base + Marine)** and **`Arkos 1.8` (2P Marine Draft 10-map specialists)** share **one** compiled Rust PyO3 module (`macro-search/v43-mp`) and auto-download verified `.pt` weights from GitHub Releases.

#### Option A — Full Local Web UI (One Command, `127.0.0.1` only)
Requires Python 3.10+ (`torch`, `numpy`), Rust (`cargo`), Go 1.22+, and Node 18+ (for `--build` on first run):
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# Auto-downloads Arkos 1.9 Universal (verified SHA256), builds Rust/Go/Web UI, opens http://127.0.0.1:18793/play
python scripts/play_local.py --model 1.9-universal --also-18 --device auto --build
```
*(No GPU? Pass `--device cpu` — works natively on Linux, macOS, and Windows with zero WSL or ROCm setup.)*

#### Option B — Lightweight CLI Play (No Go / No Node Needed)
```bash
cd macro-search/v43-mp && cargo build --release -p arknova-py
mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll pylibs\arknova_rs.pyd
cd ../..

# Human (seat 0) vs Arkos 1.9 Universal (seat 1) in terminal, or --mode ai-vs-ai
python -m arkos_bot_api.cli_play --model 1.9-universal --preset medium --ruleset marine --draft --maps map0,plana
```

---

### Cross-Engine AI Battles (`arkos_bot_api` — e.g., `collinfeng/ark-nova-ai` or Any Third-Party Bot)

Any external Ark Nova AI (Python, Rust, Go, C++, Node) can play fair **paired mirror matches** (`WR`, `ΔVP ± SE`, `T`, `EF = (VP + 114) / T`, strictly zero-leak public + own-hand JSON observations) against `Arkos 1.8` or `Arkos 1.9 Universal`:

#### Mode 1 — Plug Your Bot into Arkos's Paired Mirror Arena (Easiest)
Expose one HTTP endpoint `POST /choose_action` (see copy-paste template [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py)), then run:
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 1.9-universal --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --draft --maps map0,plana
```

#### Mode 2 — Call Arkos from Your Own Match Harness (HTTP REST or UCI/GTP `--stdio`)
```bash
# Start Arkos HTTP server (GET /health, POST /sessions, POST /sessions/{id}/act, POST /act_from_history)
python -m arkos_bot_api.server --model 1.9-universal --preset high --port 18800

# Or spawn language-agnostic JSON-Lines subprocess (UCI/GTP style)
python -m arkos_bot_api.server --stdio --model 1.8-omni-3b --preset high
```
Full JSON protocol specification, zero-leak guarantees, and action-key format: **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**.

---

### Branches, Releases & Quick Build

- **Branches**:
  - **`main`**: Clean, verified snapshot of all completed engines (`Arkos 1.8`, `Arkos 1.9 Universal`, `Arkos 2.0 @ a7c456e`, `MacroSearch v4.3 / v4.3-MP`, frozen Oracle, `arkos_bot_api`, portable `web-18793`, docs, and benchmarks).
  - **`arkos20-v3-wip`**: Latest in-progress `Arkos 2.0 v3` engine & PPO development snapshot (`2026-12-16 17:08`).
- **Releases (Model Checkpoints)**:
  - **[`arkos-1.9-universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)** (**Latest**): Deployed `arkos_1.9_universal_600m.pt` (`71.5 MB`, `V_obs` zero-leak verified) + `SHA256SUMS.txt` & held-out reports.
  - **[`arkos-1.8`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.8)**: Core `Arkos 1.8` models (`arkos_1.8_omni_3b.pt`, `arkos_1.8_map0_3b.pt`, `arkos_1.8_map0_pro_1b.pt`, `arkos_1.8_mapa_pro_1b.pt`, plus `MODEL_CARD.md` & `MANIFEST.json`).
  - **[`arkos-2.0-preview-2.15b`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0-preview-2.15b)** (Pre-release): `Arkos 2.0 (M5-Large v2)` bf16 EMA milestones (`ema_2000M_bf16.pt`, `ema_2150M_bf16.pt`) + `eval_2000M_verified.json` & `config.json`.
- **Quick Build (Rust + PyO3)**:
  ```bash
  cd macro-search/v43-mp
  cargo build --release -p arknova-py
  # Copy compiled cdylib (check $CARGO_TARGET_DIR if set):
  mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so
  ```
  See [`docs/MAIN_TRAINING_HANDOFF_V4.md`](docs/MAIN_TRAINING_HANDOFF_V4.md) and [`docs/ARKOS_2_0_DESIGN_IDEAS.md`](docs/ARKOS_2_0_DESIGN_IDEAS.md) for full training, evaluation, and search recipes.

### Acknowledgements & Asset Attribution
- Reference card artwork, game icons, and UI material atlases used in the Web UI are credited to [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) ([Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)). See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`third-party/`](third-party/) for full manifests and notices.
