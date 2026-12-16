# Arkos ——《方舟动物园》（Ark Nova）高性能 Rust + PyTorch 强化学习与零泄漏搜索系统

[English README](README.md) | **中文说明（重点：`Arkos 1.8` / `Arkos 1.9 Universal`）**

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，涵盖基础版 Base 与海洋世界扩展 Marine Worlds、**2–4 人全人数**、**全 25 张地图**）的高性能 AI 训练与搜索系统，包含：
- **位级一致的 Rust 规则引擎**（`arknova-rs`，与冻结 Python 规则基准严格 `0.0-diff` Parity）；
- **大规模 `bf16` PPO 自博弈模型家族**（已完结发布的 **`Arkos 1.8`** 与 **`Arkos 1.9 Universal`**，以及在研的 `Arkos 2.0`）；
- **严格零信息泄漏的公共信息决定化搜索器**（**`MacroSearch v4.3`** 与多人通用版 **`v4.3-MP`**）。

> **在线试玩（纯静态 GitHub Pages · WASM 离线版）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(基于 18793 前端去联机改造 + 纯 Go WebAssembly 全 25 图基础/海洋规则引擎与内置启发式 AI，零后端、免下载权重、点开即玩；本地满血 Arkos 1.8 / 1.9 Universal 神经网络强 AI 源码见 [web-18793/](web-18793/)。)*

> **预训练模型权重（`.pt`）下载**：所有里程碑权重均托管在 [GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)，保持 Git 仓库轻量、可快速克隆。

---

## 一、核心评估口径说明

本项目全部留出集（Held-out）验收评测均严格执行以下标准：
- **零泄密与零截断**：使用冻结留出种子（`20261209` / `20262000`），要求 **`fail = 0, trunc = 0`**；
- **严格零暗信息泄漏**：外部对弈与根节点评估严格使用独立校准的公共观测价值头 **`V_obs`**（`v_obs_priv_leak = 0.0`, `frozen_drift = 0.0`）；搜索树内部仅对经 6-zone × 4-phase 公开信息合法重采样后的假设世界使用 `V_world`（经 Rust 0-bit 泄露单测锁死）；
- **统一效率指标 `EF`**：除胜率 `WR`、配对净胜分 `ΔVP`、单人回合数 `T` 外，全程汇报得分效率：
  $$\mathrm{EF} = \frac{\mathrm{VP} + 114}{T}$$

---

## 二、`Arkos 1.8` 系列（2P 海洋轮抽 10 图旗舰家族 · 17/17 全部结项）

### 2.1 模型架构与命名规范
- **命名规则**：`Arkos 1.8 <适用范围> <阶段决策数>`，其中 `1.8` 代表 `v18` 编码代际。
- **架构演进**：
  - `M3v3`（`6.0M` 参数）：早期单图 `map0` 里程碑底座（`286M` → `1B` → `3B`，以及纯赞助商 II 探索分支 `Map0-SP2 300M`）；
  - `M4`（`10.9M` 参数）：10 图通用底座 **`Arkos 1.8 Omni 3B`**（`set_film` 集合编码 + 3-hop HexGNN，关闭 `map_layer_scale`），再以此为起点对 10 张地图分别进行 `1B` 专精（50% 同图自博弈 + 50% 异图对抗），产出 10 个 **`Map*-Pro 1B`** 单图冠军。
- **单文件双用（`V_obs = Yes`）**：在完全冻结策略与编码器权重（`frozen_drift = 0.0`）的前提下后置校准 `V_obs` 头（全阶段 `ECE = 0.72%–1.73%`），单份 `.pt` 文件同时服务 0-sim Greedy 与 `MacroSearch v4.3`。

### 2.2 `Arkos 1.8` 全量 17 模型注册表与留出集战绩
完整注册清单与 `SHA256` 见 [`docs/models/arkos-1.8/MODEL_CARD.md`](docs/models/arkos-1.8/MODEL_CARD.md) 与 [`docs/models/arkos-1.8/MANIFEST.json`](docs/models/arkos-1.8/MANIFEST.json)：

| 官方型号 | 架构（参数量） | `V_obs` 校准 | 0-sim 留出集核心表现（`seed=20262000`, `200g`, `fail=0, trunc=0`） |
| :--- | :---: | :---: | :--- |
| **Arkos 1.8 Omni 3B** | `M4 (10.9M)` | 已校准 (`ECE 1.49%`) | **10 图通用主力基座**：10 图胜 `Map0 3B` **`91.0% / +34.05 VP`** |
| **Arkos 1.8 Map0 3B** | `M3v3 (6.0M)` | 已校准 | 纯 `map0` 3.00B 单图标杆 |
| **Arkos 1.8 MapA-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`68.0% (+9.46 VP, EF=4.51)`**；异图 **`96.5% (+41.02 VP, EF=4.62)`** |
| **Arkos 1.8 Map0-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`61.0% (+5.78 VP, EF=4.14)`**；异图 **`85.0% (+26.16 VP, EF=4.33)`** |
| **Arkos 1.8 Map7A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`64.5% (+7.32 VP, EF=4.04)`**；异图 **`66.2% (+7.60 VP, EF=4.04)`** |
| **Arkos 1.8 Map3A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`63.2% (+5.28 VP, EF=4.00)`**；异图 **`62.2% (+6.38 VP, EF=4.04)`** |
| **Arkos 1.8 Map2A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`62.0% (+6.80 VP, EF=4.13)`**；异图 **`58.0% (+6.16 VP, EF=4.04)`** |
| **Arkos 1.8 Map4A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`57.8% (+3.50 VP, EF=4.06)`**；异图 **`54.2% (+4.89 VP, EF=3.97)`** |
| **Arkos 1.8 Map5A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`59.2% (+5.24 VP, EF=3.94)`**；异图 **`51.2% (+1.36 VP, EF=3.93)`** |
| **Arkos 1.8 Map6A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`58.0% (+4.93 VP, EF=3.82)`**；异图 **`50.0% (-1.52 VP, EF=3.78)`** |
| **Arkos 1.8 Map1A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`63.0% (+7.62 VP, EF=3.95)`**；异图 **`45.2% (-0.40 VP, EF=3.82)`** |
| **Arkos 1.8 Map8A-Pro 1B** | `M4 (10.9M)` | 已校准 | 镜像胜 `Omni 3B` **`59.8% (+7.08 VP, EF=3.76)`**；异图 **`55.8% (-1.50 VP, EF=3.74)`** |
| **Arkos 1.8 Map0-SP2 300M** | `M3v3 (6.0M)` | Greedy | 正交赞助商 II 流派分支（`Build II=0%`, `SponII=100%`），等算力对 `Map0 286M` `46.0% (-1.24 VP)` |

> **100,000 局 10 图专精跨图天梯实证结论**（`45 × 2,000g` 异图矩阵）：
> `MapA (93.46%, EF=4.63)` >> `Map0 (78.42%, EF=4.32)` >> Tour S 档 `Map7A (59.24%) / Map3A (56.73%) / Map2A (56.10%, EF=4.06)` > A 档 `Map4A (52.21%)` > B 档 `Map6A (45.00%) ≈ Map5A (44.92%) ≈ Map1A (43.11%) ≈ Map8A (42.69%)`。全部 10 个单图专精在 0-sim 镜像均以 `+4.32 ~ +8.01 VP`（`p < 1e-12`）击败 `Omni 3B`。

---

## 三、`Arkos 1.9 Universal 600M`（全人数 / 全规则 / 全 25 图现役冠军）

**`Arkos 1.9 Universal 600M`** 是本项目的**现役通用主力模型**（[Release 下载](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)），以单个权重文件完整覆盖 **2P / 3P / 4P × 基础版 / 海洋世界（轮抽 & 非轮抽）× 全 25 张地图**。

### 3.1 关键技术突破
1. **全规则多人 Rust 引擎 Parity（`Stage U1`）**：在 [`arknova-rs-u19/`](arknova-rs-u19/) 实现基础版 + 海洋世界 2P/3P/4P × 25 图完整规则，43/43 交叉对拍校验与 Python 权威基准严格 `0.00e+00` 偏差。
2. **2P → 4P 无损外科嫁接（`Stage U2`）**：从 `Arkos 1.8 Omni 3B`（2P）无损扩充座位编码至 `max_seats = 4`（`18.73M` 参数，`assume_full_seats = False`，2P 初始输出误差 `1.5e-6`），再以混合排名零和回报（Hybrid Rank Zero-Sum）在全模式混合池上完成 `600M` 决策多座位 PPO 训练。
3. **严格零泄漏 `V_obs` 校准**：`frozen_drift = 0.0`、`v_obs_priv_leak = 0.0`（详见 [`docs/models/arkos-1.9/vobs_600M_report.json`](docs/models/arkos-1.9/vobs_600M_report.json)），文件 `SHA256`：`a3c7a73d45f8e1f2ef9c9b4f9cc2087ad75c2fd8d698dceaf90980be9ee39baa`。

### 3.2 留出集全量验收战绩（`seed=20261209`, 0-sim Greedy, `fail=0, trunc=0`）

#### (1) 对阵前代通用模型 `1.6 Universal (ema_289M.pt)`（8 套完整模式，共 264 局）

| 测试模式 | 局数 | `1.9 Universal` 首名胜率 | 平均名次 | 配对净胜 `ΔVP` | `1.9` vs `1.6` 均分 `VP` | 得分效率 `EF` (`1.9` vs `1.6`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **2P 海洋轮抽（老 10 图）** | 24 | **`100.0%`** | `1.00` | **`+36.50`** | `+20.9` vs `-15.6` | **`4.10`** vs `2.96` |
| **2P 海洋轮抽（新扩 7 图）** | 24 | **`95.8%`** | `1.04` | **`+44.38`** | `+23.7` vs `-20.7` | **`3.95`** vs `2.64` |
| **2P 海洋非轮抽（全 25 图）** | 24 | **`95.8%`** | `1.04` | **`+35.13`** | `+20.0` vs `-15.1` | **`3.82`** vs `2.78` |
| **2P 基础版（全 25 图）** | 24 | **`100.0%`** | `1.00` | **`+66.29`** | `+17.2` vs `-49.1` | **`4.07`** vs `1.98` |
| **3P 海洋轮抽（全 25 图）** | 36 | **`88.9%`** | `1.14` | **`+40.93`** | `+19.7` vs `-21.2` | **`4.21`** vs `2.88` |
| **3P 基础版（全 25 图）** | 36 | **`100.0%`** | `1.00` | **`+58.53`** | `+15.9` vs `-42.6` | **`4.02`** vs `2.18` |
| **4P 海洋轮抽（全 25 图）** | 48 | **`86.5%`** | `1.14` | **`+40.12`** | `+19.5` vs `-20.6` | **`4.24`** vs `2.93` |
| **4P 基础版（全 25 图）** | 48 | **`97.9%`** | `1.02` | **`+64.54`** | `+16.6` vs `-48.0` | **`4.15`** vs `2.07` |

#### (2) 2P 对阵 `Arkos 1.8 Omni 3B`（共 150 局，验证无遗忘与泛化反超）

| 2P 测试集 | 局数 | `1.9 Universal` 胜率 | 配对净胜 `ΔVP` | `EF` (`1.9` vs `1.8 Omni 3B`) |
| :--- | ---: | ---: | ---: | :---: |
| 海洋轮抽（老 10 图） | 50 | `48.0%` | `-1.64` | `3.85` vs `3.90`（基本打平 3B 专精十图底座） |
| **海洋轮抽（新扩 7 图）** | 50 | **`67.0%`** | **`+8.34`** | **`3.85`** vs `3.59`（显著反超） |
| **基础版（全 25 图）** | 50 | **`63.0%`** | **`+11.58`** | **`3.68`** vs `3.33`（显著反超） |

#### (3) 叠加 `MacroSearch v4.3-MP` 搜索（对阵 0-sim Greedy）
- **2P**：**`100.0%`** 首名胜率，**`EF = 4.56`**；
- **3P**：**`72.2%`** 首名胜率（3 人基线 33.3%），**`EF = 4.55`**；
- **4P**：**`58.3%`** 首名胜率（4 人基线 25.0%），**`EF = 4.34`**。

---

## 四、`MacroSearch v4.3 / v4.3-MP` 零泄漏搜索器

源码位于 [`macro-search/v43/`](macro-search/v43/)（2P）与 [`macro-search/v43-mp/`](macro-search/v43-mp/)（2P–4P），原生赋能 `Arkos 1.8`、`1.9 Universal` 及后续代际：
- **三阶段 Paired-CRN Student-t 统计赛跑（`K = 24 → 64 → 128`）** + 回合复合宏动作 + 2-Ply/3-Ply 前瞻；
- **Public-Info v2 严格零泄漏决定化**：修复洗牌幽灵牌、`Pouch` 泄露、终局弃牌与轮抽信息边界，经 6-zone × 4-phase Rust 0-bit 泄露单测锁死；
- **Zero-Copy `Packed-Obs` + 原生 `torch.cuda.CUDAGraph()`**：累计 `> 1,500,000` 次 100% 命中、`0` 次 eager 回退，综合提速 **`~2.07×`**；
- **`T1-2` Soft-Rao-Blackwell + `T1-4` `piKL`-Boltzmann 对手软化**：消除决定化世界中的“全知对手幻觉”，留出集 `20261209`（100g）直胜前代冠军 `v4.1 (Gen4_Titan)` **`54.0%`**（胶着局 `|VP| ≤ 5` 胜率达 **`68.4%`**）。

---

## 五、`Arkos 2.0` 研发前沿（预览版）

- **目标**：以 `M5-Large v2`（`43.96M` 参数、`CrossEntityBridge` + 50/50 共享与 4 专家 `Policy MoE` + `v19` 17 家族地图特征 + 12 个无偏持续收益辅助头）从零训练统一 25 图多流派底座（打破单一路线锁死）。
- **当前进度**：已完成至 **`2.15B` 决策**（`2.00B` 全 25 图胜 `1.50B` `61.5%–68.6% / +8.7 ~ +13.4 VP`，新扩 7 图追平 `1.8 Omni 3B` `EF 3.610 vs 3.628`）；最新 `v3` 架构改进同步在 [`arkos20-v3-wip`](https://github.com/1571379714-creator/arkos-arknova-ai/tree/arkos20-v3-wip) 分支持续推进。详报见 [`docs/MAIN_TRAINING_HANDOFF_V4.md`](docs/MAIN_TRAINING_HANDOFF_V4.md) 与 [`docs/ARKOS_2_0_DESIGN_IDEAS.md`](docs/ARKOS_2_0_DESIGN_IDEAS.md)。

---

## 六、模型下载（GitHub Releases）与仓库结构

### Releases 快捷入口
| Release 标签 | 定位 | 核心权重 |
| :--- | :---: | :--- |
| **[`arkos-1.9-universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)** | **Latest 现役推荐** | `arkos_1.9_universal_600m.pt` (`71.5 MB`) + `SHA256SUMS.txt` + 全量留出评测 JSON |
| **[`arkos-1.8`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.8)** | 2P 十图经典旗舰 | `arkos_1.8_omni_3b.pt` (`60.3 MB`)、`map0_3b.pt`、`map0_pro_1b.pt`、`mapa_pro_1b.pt` + Model Card |
| **[`arkos-2.0-preview-2.15b`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0-preview-2.15b)** | Pre-release 研究预览 | `ema_2000M_bf16.pt` (`84.4 MB`)、`ema_2150M_bf16.pt` (`84.4 MB`) + 600 局验证 JSON |

### 仓库目录导航
- [`arkos_bot_api/`](arkos_bot_api/)：**跨平台外部对战 SDK**（HTTP REST 服务、UCI/GTP `--stdio` 管道、配对镜像裁判 `match_runner`、终端人机 `cli_play`、零泄漏状态清洗与 GitHub Releases 权重自动下载校验）
- [`scripts/play_local.py`](scripts/play_local.py)：**一键跨平台本地 Web UI 启动器**（自动下载权重 + 自动编译 Rust/Go/前端，支持 Linux / macOS / Windows，CUDA / ROCm / CPU，仅监听 `127.0.0.1`）
- [`web-18793/`](web-18793/) & [`web-wasm/`](web-wasm/)：去联机本地完整版 Web UI（已彻底解除 Windows/WSL/ROCm 硬编码）与 GitHub Pages 纯静态 WASM 版
- [`arknova-rs-u19/`](arknova-rs-u19/)：`Arkos 1.9 Universal` 2P–4P 全规则引擎与多座位训练源码
- [`arknova-rs/`](arknova-rs/)：`Arkos 2.0` 25 图引擎与 PPO 主线（`arkos20-25map @ a7c456e`）
- [`macro-search/v43/`](macro-search/v43/) & [`macro-search/v43-mp/`](macro-search/v43-mp/)：`MacroSearch v4.3` 与多人版 `v4.3-MP` 源码（**编译一份 `v43-mp` 即可同时驱动 `Arkos 1.8` 与 `1.9 Universal`**）
- [`oracle/python-marine-draft/`](oracle/python-marine-draft/)：冻结 Python 规则真值源（0-diff Parity 验证基准）
- [`research/opt_pipeline/`](research/opt_pipeline/)：搜索与训练协同研究实验（`T1–T4`、`v4.3`、`Free5`、`arkos19_v43_mp`）
- [`benchmarks/`](benchmarks/) & [`docs/`](docs/)：全量评测 JSON、`metrics.jsonl` 与完整设计/交接文档

---

## 七、本地下载运行 `Arkos 1.8 / 1.9 Universal`（跨平台一键上手）

**无需 WSL、无需 ROCm、无需手工改路径**：支持 Linux / macOS / Windows，支持 NVIDIA CUDA / AMD ROCm / 纯 CPU。

### 方式 A：一键启动完整图形界面（`127.0.0.1` 本地 Web UI）
需要 Python 3.10+（`pip install torch numpy`），首次加 `--build` 自动编译需 Rust (`cargo`)、Go 1.22+、Node 18+：
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动从 GitHub Releases 下载并校验 SHA256，编译 Rust/Go/前端，启动 http://127.0.0.1:18793/play
python scripts/play_local.py --model 1.9-universal --also-18 --device auto --build
```
*(无独立显卡时传 `--device cpu` 即可流畅游玩 0-sim 或轻/中档 `MacroSearch`)*

### 方式 B：极简终端人机 / AI 对战（免 Go、免 Node）
只需编译一次 `macro-search/v43-mp` 的 Rust 扩展（同时兼容 `1.8` 和 `1.9 Universal`）：
```bash
cd macro-search/v43-mp && cargo build --release -p arknova-py
mkdir -p pylibs && cp target/release/libarknova_rs.so pylibs/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll pylibs\arknova_rs.pyd
cd ../..

# 终端人机对战（自动下载校验 Arkos 1.9 Universal）
python -m arkos_bot_api.cli_play --model 1.9-universal --preset medium --ruleset marine --draft --maps map0,plana
```

---

## 八、与第三方引擎跨引擎对战（适配 `collinfeng/ark-nova-ai` 等外部 AI）

外部项目（无论 Python / Rust / Go / C++ / Node）无需理解我们的内部特征张量（`v18` 编码或 `PinnedStagingBuffer`），可直接通过 **`arkos_bot_api`** 的标准语义 JSON 协议与 **`Arkos 1.8` / `1.9 Universal`**（0-sim 或 `MacroSearch v4.3 / v4.3-MP`）开展公平配对镜像赛（自动计算 `WR`、`ΔVP ± SE`、`T`、`EF = (VP + 114) / T`，严格零暗信息泄漏）：

### 接入路径 1（最推荐）：把外部 AI 接进 Arkos 配对镜像裁判机
外部 AI 只需暴露一个 `POST /choose_action` 接口（拷贝模板 [`arkos_bot_api/examples/example_external_bot_server.py`](arkos_bot_api/examples/example_external_bot_server.py) 改 1 个函数），然后运行：
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 1.9-universal --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot \
  --deals 20 --ruleset marine --draft --maps map0,plana
```

### 接入路径 2：把 Arkos 当作标准 HTTP / UCI 引擎接入外部裁判机
```bash
# 启动 HTTP REST 引擎服务（默认 127.0.0.1:18800，提供 /sessions 与无状态 /act_from_history）
python -m arkos_bot_api.server --model 1.9-universal --preset high --port 18800

# 或以语言无关的 --stdio JSON-Lines 子进程接入（类似象棋 UCI / 围棋 GTP）
python -m arkos_bot_api.server --stdio --model 1.8-omni-3b --preset high
```
完整双语协议规范、零泄漏观测字段清单、动作语义 Key 示例及客户端模板见：**[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**。

---

## 致谢与素材署名
- 静态网页版及本地 UI 的参考站卡面、游戏图标与组件素材源自 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（开源仓库 [Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)），完整清单与许可声明见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) 与 [third-party/](third-party/)。
