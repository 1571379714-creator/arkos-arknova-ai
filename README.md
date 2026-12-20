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

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，覆盖基础版 Base 与海洋世界扩展 Marine Worlds、**2P–4P 全人数**、**全 25 张地图**）的高性能 AI 研究与工程系统，集成位级一致的 Rust 规则引擎（`arknova-rs`，与冻结 Python 规则基准严格 `0.0-diff` Parity）、大规模 `bf16` PPO + `CRN-RGSC` 自博弈模型家族（现役双旗舰 **`Arkos 2.0 (4.5B)`** 与 **`Arkos 1.9 Universal (600M)`**），以及严格零信息泄漏的公共信息决定化搜索器（**`MacroSearch v4.3 + Learned BeliefNet V1`** / **`v4.3-MP`**）。

**Arkos** is a research and engineering project building superhuman AI agents for **Ark Nova** (Base + Marine Worlds, **2P–4P**, **all 25 zoo maps**), powered by a bit-exact Rust game engine (`arknova-rs`, `0.0-diff` parity against the frozen Python rules oracle), large-scale `bf16` PPO + `CRN-RGSC` self-play (**`Arkos 2.0 (4.5B)`** & **`Arkos 1.9 Universal (600M)`**), and zero-leak public-information determinization search (**`MacroSearch v4.3 + Learned BeliefNet V1`** / **`v4.3-MP`**).

> **在线试玩 / Live Playable Demo（纯静态 GitHub Pages · 离线 WASM / Pure-Static Offline WASM）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> - **中文**：零后端、免下载权重、已移除联机模块——全 25 图基础/海洋规则与内置 Go WASM 启发式 AI 100% 本地浏览器运行；如需本地满血 `Arkos 2.0 (4.5B) + BeliefNet V1` & `Arkos 1.9 Universal` 神经网络图形界面，见 [`web-18793/`](web-18793/) 与 [`scripts/play_local.py`](scripts/play_local.py)。  
> - **English**: Zero backend, zero weight download, remote multiplayer removed — full 25-map Base + Marine Worlds rules & built-in Go WASM heuristic AI run 100% locally in your browser. For the full local `Arkos 2.0 (4.5B) + BeliefNet V1` & `Arkos 1.9 Universal` neural AI Web UI, see [`web-18793/`](web-18793/) and [`scripts/play_local.py`](scripts/play_local.py).

> **预训练模型权重 / Milestone Weights (`.pt`)**：所有正式发布权重均托管于 **[GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)**（保持 Git 仓库轻量、克隆迅速）。  
> All release checkpoints are hosted cleanly via **[GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)** to keep this repository lightweight and fast to clone.

---

<a id="zh"></a>
## 简体中文

> [切换至 English ↓](#en) · [查看 `Arkos 2.0 / 1.9 Universal` 完整中文评测详表 (`README_ZH.md`)](README_ZH.md)

### 核心里程碑与留出集验证战绩

所有验收评测均采用严格配对发牌（paired deals）、严格零暗信息泄漏（`frozen_drift = 0.0`, `max_leak = 0.0`）、`fail = 0, trunc = 0`，并统一报告胜率（`WR`）、配对净胜分（`ΔVP`）、平均单人回合数（`T`）及得分效率 **`EF = (VP + 114) / T`**。

#### 1. `Arkos 2.0`（`M5-v4-20M`, `4.5B + CRN-RGSC`, 2P 海洋轮抽全 25 图旗舰 · 已完结发布）
- **单文件全能旗舰权重**：[`arkos_2.0_4.5b_multihead.pt`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)（`105.22 MiB`），以单个 `20.03M` 统一 Dense 网络（`v18 + v19` 17 家族地图特征）取代前代 10 图多模型体系，**完整覆盖全 25 张地图**（含对称/异图与推广卡），经 **多流派蒸馏 → `3.0B` PPO+PFSP → `4.5B` `CRN-RGSC 70/30` 中残局定向强化 → M0 冻结多头校准** 锻造而成。
- **官方保留测试集 Holdout `20262000`（`5 × 5,000g = 25,000g`, `200g/图`, 0-sim Greedy, 零过拟合）**：
  - **vs `Arkos 1.9 Universal 600M`**：**`68.86% ± 0.63%`**（`p = 1.3e-199`）、**`+11.24 ± 0.31 VP`**（`t = +36.33`）、**`EF = 4.079`**（`T = 32.11`）、**`25/25` 全图横扫**（`S10 +13.02 / B7 +10.07 / H1 +6.73 / D7 +10.50`）。
  - **vs `Arkos 2.0 3.0B`**：**`52.70% ± 0.62%`**（`p = 1.45e-5`）、**`+1.60 ± 0.31 VP`**、均值回合压破 32 大关（**`T = 31.95`**）、**`22/25` 图胜**。
  - **vs `ema_600M` / `P1_no_sp` / `P2_no_bu`**：分别 **`63.76% (+7.17 VP)`** / **`65.79% (+9.02 VP)`** / **`66.30% (+8.49 VP)`**，全部 **`25/25` 图全胜**。
- **零泄漏多头校准（`frozen_drift = 0.0, max_leak = 0.0`）**：
  - **`V_obs`**：**`ECE = 0.0143`**（较 `3.0B` 降 `30.6%`）；
  - **`BeliefFinal`（17-way 终局卡推断，`T = 0.80`）**：**`NLL gain = +0.3309`**（信息增益较 `3.0B` 暴涨 `+50%`，`Top-1 = 18.08% [2.89×]`、`Top-3 = 44.88%`、`Top-5 = 63.07%`）；
  - **`BeliefHand`（16-way 手牌推断）**：`macro_auc = 0.6741`；**`S2 Uncertainty`**：`info_gap r = 0.4353`。
- **搜索端 `2.6×` 复利放大（`MacroSearch v4.3-Fast`, 100g, 25 图, Dev `20265000`）**：`4.5B` 对 `3.0B` 取得 **`60.5% (p = 0.034) / +3.77 ± 2.18 VP`（快图 `+8.38 VP`） / `EF = 4.256 vs 4.126 (+0.1295)`**。详表见 [`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md) 与 [`docs/M0_M1_M2_RESULTS_REPORT_20261220.md`](docs/M0_M1_M2_RESULTS_REPORT_20261220.md)。

#### 2. `Arkos 1.9 Universal 600M`（2P / 3P / 4P × 基础版 & 海洋世界 × 全 25 图 · 多人/基础通用旗舰）
- **定位与架构**：`18.73M` 参数（`v18`, `max_seats = 4`, `assume_full_seats = False`），完整承接 **3–4 人全模式** 与 **2P 基础版 / 非轮抽 / 和平模式**。
- **留出集对阵 `1.6 Universal`（`seed=20261209`, 0-sim Greedy, 8 套模式共 264 局）**：跨 2P/3P/4P 基础版与海洋世界实现 **`86.5%–100.0%`** 首名胜率、**`+35.1 ~ +66.3 VP`**、`EF = 3.82–4.24`。
- **叠加 `MacroSearch v4.3-MP`（对阵 0-sim Greedy）**：2P **`100.0% (EF 4.56)`**、3P **`72.2% (EF 4.55)`**、4P **`58.3% (EF 4.34)`**。

#### 3. `MacroSearch v4.3 + Learned BeliefNet V1` & `v4.3-MP`（零泄漏公共信息决定化搜索器）
- 三阶段 Paired-CRN Student-t 统计赛跑（`K = 24 → 64 → 128`），搭配 **Public-Info v2**（Rust 6-zone × 4-phase 0-bit 隐藏信息泄漏单测锁死）、**Zero-Copy `Packed-Obs`**、原生 **CUDA / ROCm HIP Graph**（`> 1.5M` 次 `0` 回退）、**Soft-Rao-Blackwell (`T1-2`)**、**`piKL`-Boltzmann 对手软化 (`T1-4`)**，以及面向 `Arkos 2.0 4.5B` 的 **`Learned BeliefNet V1`**（推荐配置：`v43_fast` 或 `v43_titan` + `--use-learned-belief --belief-final-temp 0.80 --belief-final-min-turn 10 --belief-hand-beta 0.35 --opp-intent-beta 0.0`）。

---

### 仓库目录结构

| 目录 / 文件 | 内容说明 |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | **正式版 `Arkos 2.0` Rust 25 图引擎 + PyO3 绑定 + `CRN-RGSC` PPO + `MacroSearch v4.3` + `Learned BeliefNet V1`**（含 4 处 Web 引擎 Parity 补丁，`cargo test 66/66` 全绿、`clippy` 零警告） |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal`（2P/3P/4P × 基础/海洋 × 25 图）引擎与多座位 PPO 训练器 |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP`（2P–4P 多人通用）搜索器与验证脚本 |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | 冻结 Python 海洋世界规则引擎与 JSON 定义（0-diff Rust Parity 真值基准） |
| [`arkos_bot_api/`](arkos_bot_api/) | 跨平台外部对战 SDK（HTTP REST、UCI/GTP `--stdio` JSONL、配对镜像裁判 `match_runner`、终端人机 `cli_play`、零泄漏观测清洗与 Releases 自动下载校验，原生支持 `2.0` 与 `1.9-universal`） |
| [`scripts/play_local.py`](scripts/play_local.py) | 跨平台一键本地 Web UI 启动器（Linux / macOS / Windows，CUDA / ROCm / CPU，仅监听 `127.0.0.1`） |
| [`web-18793/`](web-18793/) | 纯本地版 Web UI（SvelteKit + Go + 可移植 Python/Rust 神经网络 Worker，自动路由 **`Arkos 2.0 4.5B + BeliefNet V1`** 与 **`Arkos 1.9 Universal`**，已彻底去联机） |
| [`web-wasm/`](web-wasm/) | GitHub Pages 纯 Go WASM 离线网页版源码 |
| [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/) | `Arkos 2.0 4.5B` 官方 Holdout `20262000` (`25,000g`)、Gate 4 (`20,000g`)、M0 多头与搜索对打原始 JSON |
| [`docs/`](docs/) | `Arkos 2.0` Model Card、M0+M1+M2 实测报告、BeliefNet 报告与研发路线文档 |

---

### 本地游玩 `Arkos 2.0 (4.5B)` & `Arkos 1.9 Universal`（Linux / macOS / Windows）

自动从 GitHub Releases 下载并 SHA256 校验 `.pt` 模型权重，支持 NVIDIA CUDA / AMD ROCm / 纯 CPU，无需 WSL 或手工改路径。

#### 方式 A：一键启动完整本地 Web UI（仅监听 `127.0.0.1`）
需要 Python 3.10+（`torch`, `numpy`），首次使用 `--build` 自动编译需要 Rust (`cargo`)、Go 1.22+ 和 Node 18+：
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动下载并校验 Arkos 2.0 (4.5B Multi-Head) + 1.9 Universal，编译 Rust/Go/Web UI，打开 http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*（无独立显卡？传入 `--device cpu` 即可在 Linux、macOS 和 Windows 原生运行；如只玩双人海洋轮抽 `Arkos 2.0`，可加 `--no-19`。）*

#### 方式 B：极简终端人机 / AI 对战（免 Go、免 Node）
```bash
# 编译 Arkos 2.0 Rust 扩展（2P 海洋轮抽全 25 图）
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..

# 终端人机（0 号位人类 vs 1 号位 Arkos 2.0 4.5B + BeliefNet V1）
python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```
*（如需 3–4 人或基础版，同样编译 `macro-search/v43-mp` 至 `pylibs/` 后传 `--model 1.9-universal --players 3 --ruleset base`。）*

---

### 跨引擎 AI 对战（`arkos_bot_api` —— 兼容 `collinfeng/ark-nova-ai` 及任意第三方 Bot）

任何外部《方舟动物园》AI（Python / Rust / Go / C++ / Node）均可与 **`Arkos 2.0 (4.5B)`** 或 **`Arkos 1.9 Universal`** 进行公平**配对镜像赛**（自动统计 `WR`、`ΔVP ± SE`、`T`、`EF = (VP + 114) / T`，严格零泄漏公开信息 + 本方手牌 JSON 观测）：

#### 模式 1：把外部 Bot 接入 Arkos 配对镜像裁判机（最简单）
只需暴露一个 `POST /choose_action` HTTP 接口（可直接复用模板 [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py)），然后运行：
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --maps map0,plana,plan13
```

#### 模式 2：在外部对战框架中调用 Arkos（HTTP REST 或 UCI/GTP `--stdio`）
```bash
# 启动 Arkos 2.0 HTTP 服务（GET /health, POST /sessions, POST /sessions/{id}/act, POST /act_from_history）
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800

# 或启动语言无关的 JSON-Lines 子进程（类 UCI/GTP 协议）
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```
完整 JSON 协议规范、零泄漏保证与动作 Key 格式详见：**[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**。

---

### Releases（模型权重下载）与快速编译

- **[`arkos-2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)**（**Latest · 2P 全 25 图旗舰**）：`arkos_2.0_4.5b_multihead.pt`（`105.22 MiB`，单文件含 `4.5B` 策略 + `V_obs` `ECE=1.43%` + `Learned BeliefNet V1`）与精简版 `arkos_2.0_4.5b_vobs.pt`（`96.12 MiB`）+ `SHA256SUMS.txt` & 官方 Holdout JSON。
- **[`arkos-1.9-universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)**（**2P–4P / 基础版通用旗舰**）：`arkos_1.9_universal_600m.pt`（`71.5 MiB`，`V_obs` 零泄漏已验）+ `SHA256SUMS.txt` & 留出集报告。

### 致谢与素材署名
- Web UI 所使用的参考卡面、游戏图标与界面素材图集致谢 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（[Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)）。完整素材清单与许可声明见 [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) 与 [`third-party/`](third-party/)。

---

<a id="en"></a>
## English

> [Switch to 简体中文 ↑](#zh) · [Full Chinese Benchmark Edition (`README_ZH.md`)](README_ZH.md)

### Key Milestones & Verified Results

All evaluations use paired deals, strict zero-leak (`frozen_drift = 0.0`, `max_leak = 0.0`), `fail = 0, trunc = 0`, and report win rate (`WR`), paired VP margin (`ΔVP`), average player turns (`T`), and scoring efficiency **`EF = (VP + 114) / T`**.

#### 1. `Arkos 2.0` (`M5-v4-20M`, `4.5B + CRN-RGSC`, 2P Marine Draft All 25 Maps — Released Flagship)
- **Single-File Flagship Checkpoint**: [`arkos_2.0_4.5b_multihead.pt`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0) (`105.22 MiB`). One unified `20.03M`-param Dense model (`v18 + v19` 17-family 25-map features) covering **all 25 zoo maps** (symmetric & asymmetric, with/without promo packs), built via **Multi-Archetype Online Distillation → `3.0B` PPO+PFSP → `4.5B` `CRN-RGSC 70/30` mid/endgame reinforcement → M0 Frozen Multi-Head Calibration**.
- **Official Holdout `20262000` (`5 × 5,000g = 25,000g`, `200g/map`, 0-sim Greedy, zero overfitting)**:
  - **vs `Arkos 1.9 Universal 600M`**: **`68.86% ± 0.63%`** (`p = 1.3e-199`), **`+11.24 ± 0.31 VP`** (`t = +36.33`), **`EF = 4.079`** (`T = 32.11`), **`25/25` maps won** (`S10 +13.02 / B7 +10.07 / H1 +6.73 / D7 +10.50`).
  - **vs `Arkos 2.0 3.0B`**: **`52.70% ± 0.62%`** (`p = 1.45e-5`), **`+1.60 ± 0.31 VP`**, sub-32 average turns (**`T = 31.95`**), **`22/25` maps won**.
  - **vs `ema_600M` / `P1_no_sp` / `P2_no_bu`**: **`63.76% (+7.17 VP)`** / **`65.79% (+9.02 VP)`** / **`66.30% (+8.49 VP)`**, all **`25/25` maps won**.
- **Zero-Leak Multi-Head Calibration (`frozen_drift = 0.0, max_leak = 0.0`)**:
  - **`V_obs`**: **`ECE = 0.0143`** (`-30.6%` vs `3.0B`);
  - **`BeliefFinal` (17-way endgame inference, `T = 0.80`)**: **`NLL gain = +0.3309`** (`+50%` over `3.0B`, `Top-1 = 18.08% [2.89×]`, `Top-3 = 44.88%`, `Top-5 = 63.07%`);
  - **`BeliefHand` (16-way hand inference)**: `macro_auc = 0.6741`; **`S2 Uncertainty`**: `info_gap r = 0.4353`.
- **Search Amplification (`MacroSearch v4.3-Fast`, 100g, 25 maps, Dev `20265000`)**: `4.5B` beats `3.0B` **`60.5% (p = 0.034) / +3.77 ± 2.18 VP`** (`FastMaps +8.38 VP`, `2.6×` amplification over 0-sim `+1.45 VP`), **`EF = 4.256 vs 4.126 (+0.1295)`**. Full card: [`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md).

#### 2. `Arkos 1.9 Universal 600M` (2P / 3P / 4P × Base & Marine × All 25 Maps — Universal Companion)
- **Architecture**: `18.73M` params (`v18`, `max_seats = 4`, multi-seat mixed-rank zero-sum PPO + zero-leak `V_obs`), serving **3P / 4P all modes** and **2P Base / Non-Draft / Peaceful** games.
- **Held-out (`seed=20261209`, 0-sim Greedy, 264g vs `1.6 Universal`)**: **`86.5%–100.0%` 1st-place WR**, **`+35.1 ~ +66.3 VP`**, `EF = 3.82–4.24` across 2P/3P/4P Base & Marine.
- **Combined with `MacroSearch v4.3-MP`**: beats 0-sim Greedy **`100.0% (EF 4.56)`** in 2P, **`72.2% (EF 4.55)`** in 3P, and **`58.3% (EF 4.34)`** in 4P.

#### 3. `MacroSearch v4.3 + Learned BeliefNet V1` & `v4.3-MP`
- 3-stage Paired-CRN Student-t race (`K = 24 → 64 → 128`) with **Public-Info v2** (0-bit leak verified), **Zero-Copy Packed-Obs**, native **CUDA / ROCm HIP Graph** (`> 1.5M` hits / `0` fallbacks), **Soft-Rao-Blackwell (`T1-2`)**, **`piKL`-Boltzmann opponent softening (`T1-4`)**, and **`Learned BeliefNet V1`** (recommended flags for `4.5B`: `v43_fast` or `v43_titan` + `--use-learned-belief --belief-final-temp 0.80 --belief-final-min-turn 10 --belief-hand-beta 0.35 --opp-intent-beta 0.0`).

---

### Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | **Finalized `Arkos 2.0` Rust 25-map engine + PyO3 + `CRN-RGSC` PPO + `MacroSearch v4.3` + `Learned BeliefNet V1`** (with 4 Web-engine Parity patches, `cargo test 66/66`, `clippy` clean) |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal` (2P/3P/4P × Base/Marine × 25-map) engine & multi-seat PPO trainer |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP` (2P–4P Universal) search engine & verification scripts |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | Frozen Python Marine Worlds rules engine & JSON definitions (0-diff Rust parity ground truth) |
| [`arkos_bot_api/`](arkos_bot_api/) | Cross-platform External Bot SDK (HTTP REST, UCI/GTP `--stdio` JSONL, paired mirror Arena `match_runner`, CLI play, zero-leak sanitizer & Releases auto-downloader for `2.0` & `1.9-universal`) |
| [`scripts/play_local.py`](scripts/play_local.py) | Cross-platform one-command local Web UI launcher (Linux / macOS / Windows, CUDA / ROCm / CPU, `127.0.0.1` only) |
| [`web-18793/`](web-18793/) | Local-only Web UI (SvelteKit + Go + portable Python/Rust neural workers routing **`Arkos 2.0 4.5B + BeliefNet V1`** & **`Arkos 1.9 Universal`**, remote multiplayer removed) |
| [`web-wasm/`](web-wasm/) | Static GitHub Pages pure-Go WASM offline web build |
| [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/) | Official `Arkos 2.0 4.5B` Holdout `20262000` (`25,000g`), Gate 4 (`20,000g`), M0 multi-head & search H2H JSONs |
| [`docs/`](docs/) | `Arkos 2.0` Model Card, M0+M1+M2 results report, BeliefNet report, and design docs |

---

### Play Locally with `Arkos 2.0 (4.5B)` & `Arkos 1.9 Universal` (Linux / macOS / Windows)

#### Option A — Full Local Web UI (One Command, `127.0.0.1` only)
Requires Python 3.10+ (`torch`, `numpy`), Rust (`cargo`), Go 1.22+, and Node 18+ (for `--build` on first run):
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# Auto-downloads & SHA256-verifies Arkos 2.0 (4.5B) + 1.9 Universal, builds Rust/Go/Web UI, opens http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*(No GPU? Pass `--device cpu` — works natively on Linux, macOS, and Windows with zero WSL or ROCm setup.)*

#### Option B — Lightweight CLI Play (No Go / No Node Needed)
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..

# Human (seat 0) vs Arkos 2.0 4.5B + BeliefNet V1 (seat 1) in terminal
python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```

---

### Cross-Engine AI Battles (`arkos_bot_api` — e.g., `collinfeng/ark-nova-ai` or Any Third-Party Bot)

Any external Ark Nova AI (Python, Rust, Go, C++, Node) can play fair **paired mirror matches** (`WR`, `ΔVP ± SE`, `T`, `EF = (VP + 114) / T`, strictly zero-leak public + own-hand JSON observations) against **`Arkos 2.0 (4.5B)`** or **`Arkos 1.9 Universal`**:

#### Mode 1 — Plug Your Bot into Arkos's Paired Mirror Arena (Easiest)
Expose one HTTP endpoint `POST /choose_action` (see copy-paste template [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py)), then run:
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --maps map0,plana,plan13
```

#### Mode 2 — Call Arkos from Your Own Match Harness (HTTP REST or UCI/GTP `--stdio`)
```bash
# Start Arkos 2.0 HTTP server (GET /health, POST /sessions, POST /sessions/{id}/act, POST /act_from_history)
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800

# Or spawn language-agnostic JSON-Lines subprocess (UCI/GTP style)
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```
Full JSON protocol specification, zero-leak guarantees, and action-key format: **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**.

---

### Releases (Model Checkpoints)

- **[`arkos-2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)** (**Latest · 2P All-25-Map Flagship**): `arkos_2.0_4.5b_multihead.pt` (`105.22 MiB`, Policy + `V_obs` `ECE=1.43%` + `Learned BeliefNet V1`) & slim `arkos_2.0_4.5b_vobs.pt` (`96.12 MiB`) + `SHA256SUMS.txt` & Holdout JSONs.
- **[`arkos-1.9-universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)** (**2P–4P / Base Universal**): `arkos_1.9_universal_600m.pt` (`71.5 MiB`, `V_obs` zero-leak verified) + `SHA256SUMS.txt` & held-out reports.

### Acknowledgements & Asset Attribution
- Reference card artwork, game icons, and UI material atlases used in the Web UI are credited to [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) ([Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)). See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`third-party/`](third-party/) for full manifests and notices.
