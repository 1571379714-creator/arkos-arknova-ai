# Arkos — Rust + PyTorch RL & Search Engine for Ark Nova

### 《方舟动物园》（Ark Nova）Rust + PyTorch 强化学习与不完全信息搜索系统

<p align="center">
  <strong><a href="#zh">简体中文</a></strong> ·
  <strong><a href="#en">English</a></strong> ·
  <strong><a href="https://arknova.141777.xyz">在线试玩 / Online Play (arknova.141777.xyz)</a></strong> ·
  <a href="https://1571379714-creator.github.io/arkos-arknova-ai/">离线试玩 / Offline WASM Demo</a> ·
  <a href="https://github.com/1571379714-creator/arkos-arknova-ai/releases">模型权重 / Releases</a> ·
  <a href="arkos_bot_api/PROTOCOL.md">对战协议 / Bot API</a> ·
  <a href="README_ZH.md">中文完整介绍与发展历程</a>
</p>

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，涵盖基础版 Base 与海洋世界扩展 Marine Worlds、**2–4 人全人数**、**全部 25 张动物园地图**）的开源 AI 研究与工程项目。项目由位级一致的 Rust 规则引擎（`arknova-rs`）、大规模自博弈强化学习模型（现役双旗舰 **`Arkos 2.0`** 与 **`Arkos 1.9 Universal`**）、零信息泄漏的公共信息搜索器（**`MacroSearch`** + **`Learned BeliefNet`**），以及去联机本地 Web UI 与跨引擎外部对战 SDK（`arkos_bot_api`）共同组成。

**Arkos** is an open-source AI research and engineering project for **Ark Nova** (Base + Marine Worlds, **2P–4P**, **all 25 zoo maps**). It combines a bit-exact Rust rules engine (`arknova-rs`), large-scale self-play reinforcement learning models (**`Arkos 2.0`** & **`Arkos 1.9 Universal`**), zero-leak public-information search (**`MacroSearch`** + **`Learned BeliefNet`**), a local-only Web UI, and a language-agnostic external bot protocol (`arkos_bot_api`).

> **在线试玩（推荐 · 完整神经网络对弈与复盘）/ Live Online Play (Recommended · Full Neural AI & Coach)**：**https://arknova.141777.xyz**  
> - **中文**：直接浏览器打开 [arknova.141777.xyz](https://arknova.141777.xyz) 即可免部署体验完整版《方舟动物园》Web UI、神经网络 AI 对弈、实时 AI 教练、跨节点强制撤回与 12 档赛后复盘（服务即将接入上线；若接入维护期间暂时无法访问，可先使用下方纯静态离线 WASM 演示或本地一键启动）。  
> - **English**: Visit [arknova.141777.xyz](https://arknova.141777.xyz) directly in your browser for zero-setup access to the full Ark Nova Web UI, neural AI opponents, live AI coach, force undo, and 12-tier post-game review (going live shortly; if temporarily unavailable during setup, try the pure-static offline WASM demo below or run locally).

> **纯静态离线试玩 / Pure-Static Offline Demo（GitHub Pages · Go WASM）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> - **中文**：免部署、免下载权重、纯前端离线运行——全 25 图基础/海洋规则与内置 Go WASM 启发式 AI 直接在浏览器本地执行；如需在自己电脑上运行满血本地 **`Arkos 2.0`** & **`Arkos 1.9 Universal`** 神经网络界面，见下方本地启动指南与 [`web-18793/`](web-18793/)。  
> - **English**: Zero backend, zero weight download, runs 100% offline in your browser with full 25-map Base + Marine Worlds rules and a built-in Go WASM heuristic AI. For the full local **`Arkos 2.0`** & **`Arkos 1.9 Universal`** neural Web UI on your own machine, see [`web-18793/`](web-18793/) and [`scripts/play_local.py`](scripts/play_local.py).

> **预训练模型权重 / Model Checkpoints (`.pt`)**：所有正式权重均托管于 **[GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)**，评测详情与模型卡请参阅 [`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md) 与 [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/)。

---

<a id="zh"></a>
## 简体中文

> [切换至 English ↓](#en) · [阅读更详细的中文发展历程与设计笔记 (`README_ZH.md`)](README_ZH.md)

### 项目发展历程

Arkos 并非一蹴而就，而是从零散的规则验证逐步演进为完整的 Rust 引擎、大规模自博弈训练与不完全信息搜索体系：

1. **起步阶段：Python 规则真值与早期原型（`Arkos 1.0 → 1.6`）**  
   项目最初从纯 Python 规则实现（[`oracle/python-marine-draft/`](oracle/python-marine-draft/)）起步，一点点啃下了《方舟动物园》基础版与《海洋世界》扩展中极其繁杂的卡牌连锁、六边形拼图与动作轮抽规则，并跑通了早期的强化学习多人数原型（如长期作为基线参照的 `Arkos 1.6 Universal`）。但 Python 模拟器的吞吐瓶颈很快就限制了策略探索与实时搜索的深度。
2. **Rust 重构与单图专精时代（`Arkos 1.8` & `MacroSearch` 奠基）**  
   为了彻底突破模拟与训练吞吐，我们将整套规则与特征编码用 Rust 重写为 `arknova-rs`，并与冻结 Python 引擎逐手对齐校验。借此算力红利，项目诞生了 **`Arkos 1.8`** 系列（以 10 张经典海洋轮抽地图为主战场，包含 10 图通用底座 `Omni` 与 10 张单图专精模型 `Map*-Pro`）。与此同时，针对不完全信息桌游中最棘手的“暗信息泄漏”和“全知对手幻觉”，我们逐步建立起了严格零泄漏的 **`MacroSearch`** 决定化搜索管线与独立公共价值头 **`V_obs`**。
3. **打通全人数与全规则（`Arkos 1.9 Universal`）**  
   为了同时覆盖 3–4 人局以及基础版、非轮抽、和平模式等多元玩法，我们在不推翻底座的前提下将座位编码与规则开关扩展至全 25 图与 2–4 人，并配合混合排名零和信号训练出单文件通用模型 **`Arkos 1.9 Universal`** 及多人搜索器 **`MacroSearch v4.3-MP`**。至今它仍在本地界面中稳定承接多人局与基础版对局。
4. **曲折破局与统一 25 图旗舰（`Arkos 2.0`）**  
   进入 **`Arkos 2.0`**，我们的目标是彻底告别繁琐的单图专精，用**单个统一模型**打穿全部 25 张地图，并打破旧代模型容易锁死在单一升级流派的局限。这一过程走过不少真实弯路：早期尝试过从零直接训练更大参数的 MoE 架构，也曾尝试在主干末端加轻量风格调制（post-trunk FiLM），结果分别暴露出训练效率滑坡、单一流派偏极以及早期建造空间特征无法真正分化的问题。  
   通过系统性的源码级红队审计与消融复盘，项目最终收敛到精炼高效的 **`M5-v4` 统一 Dense 架构**：结合 `v19` 地图家族解耦编码（让原版与 A 面双生图共享迁移能力、同时避免新扩展图被稀释）、多流派教师在线蒸馏打破策略惯性、大规模 PPO + PFSP 自博弈，并在中后期引入 **`CRN-RGSC`**（混合完整开局与中残局关键帧重开强化）来打磨后半程决策。随后，在完全冻结策略主干的前提下，为模型补齐了同分布零泄漏 **`V_obs`** 与 **`Learned BeliefNet V1`**（直接从公开局势推断对手的终局计分卡与暗手牌倾向），并完成与 Web 规则引擎的一致性收口，正式取代 `Arkos 1.8` 成为双人海洋轮抽全 25 图现役旗舰。
5. **走向开放生态与后续演进（`Arkos 2.1+`）**  
   为了让所有玩家和 AI 开发者都能直接上手体验或接入评测，我们移除了本地 Web UI 中的远程联机代码，整理出跨平台一键启动器，并设计了语言无关的 `arkos_bot_api`（支持 HTTP REST、UCI/GTP 风格 `--stdio` 与配对镜像裁判机）。后续研究正围绕更强的表示结构、历史感知信念建模与搜索-训练协同继续推进。

### 核心组成与特性

- **双旗舰自动分工**：
  - **[`Arkos 2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)**：单文件统一覆盖 **2P 海洋世界轮抽全 25 张地图**（含对称/异图与推广卡），内置零泄漏 `V_obs` 与 `MacroSearch v4.3`（生产默认锁定经实证验证的 `C*_Uniform` 配方：`tam=0, soft=2, dsc=True`，`Learned BeliefNet V1` 作为可选研究头保留）。
  - **[`Arkos 1.9 Universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)**：单文件覆盖 **2P / 3P / 4P × 基础版 & 海洋世界（轮抽/非轮抽/和平）× 全 25 张地图**（2P 多层搜索；3P/4P 当前为 1-ply `v4.3-MP`）。
- **全游戏规则与数据权威核查（Base + Marine Worlds + Promo）**：对照实体印刷卡面、Feuerland 官方规则书/术语表与 BGA 官方裁定，完成 Python、Rust 2P (`arknova-rs`)、Rust 4P (`macro-search/v43-mp` & `arknova-rs-u19`)、Go 与前端五端一致性收口——包含修复 Issue #2（`129` 地质学中档岩石 `4→3`、`279` 海底隧道 `wave=true`、`482` 绿森蚺 `water=1`、`Map 2a` `(4,2)` 水格）、Issue #3（基础大学声望与地图格奖励可自由排序）、爬行馆容量 `7→5`、推广卡 `#282` 宣传团队、海底隧道水域计数、合作动物园/建筑放置/保护项目同时奖励排序，以及基础版 16 张赞助商即时效果与地图奖励块对齐。
- **双语 AI 原生 Web UI + 可选完整卡面图片模式**：
  - **中英文实时切换（`zh-CN` / `en-US`）**：覆盖大厅、对局桌面、AI 教练胜率曲线、赛后 K 线复盘、牌库与教学提示；
  - **三套卡面视觉样式自由切换**：新增完整双语 **「新版图片 / Card Art」** 模式（内置 707 张本地 WebP：全部 299 张中英文整卡含补齐的海洋保护项目 `133–139`、水豚 `561` 与海洋覆盖卡面 + 50×2 张行动卡），并保留 **「原版样式 / Classic」** 与 **「自绘 / Vector」** 可选切换（图片缺失自动回退）；
  - **跨不可撤回节点强制撤回（Force Undo）**：全 AI 非实战考核模式下可跨翻牌/随机节点一键强制撤回或回放定点回退；考核模式严格锁定防作弊；含真人对手时自动走全体真人对手一致同意审批流；
  - **12 档四维去噪赛后评价（`S+ / S / S- / A+ / A / A- / B+ / B / B- / C / D / F`）**：按实战成果（40%）+ 战略决策（28%）+ 失误控制（17%）+ 局势掌控（15%）连续计分，过滤摸牌运气、`V_obs` 抖动与高分支选格误判，并展示四维拆解条。
- **位级一致的 Rust 规则引擎与零泄漏搜索**：`arknova-rs` 与 Python 规则基准严格 0-diff 对齐；采用公共信息事件追踪、合法重采样决定化、独立校准公共价值头 `V_obs` 与 CUDA / ROCm HIP Graph 加速。
- **开放的跨引擎对战协议**：任意语言编写的第三方《方舟动物园》Bot 均可通过 HTTP 或 `--stdio` 与 Arkos 进行公平的配对镜像赛。

---

### 仓库目录结构

| 目录 / 文件 | 内容说明 |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | 正式版 `Arkos 2.0` Rust 25 图引擎、PyO3 绑定、`CRN-RGSC` PPO 训练栈、`MacroSearch` 与 `Learned BeliefNet V1` |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal`（2P–4P × 基础/海洋 × 25 图）引擎与多座位 PPO 训练器 |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP`（2P–4P 多人通用）搜索器与验证脚本 |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | 冻结 Python 规则引擎与静态卡牌/地图数据（Rust 一致性校验基准） |
| [`arkos_bot_api/`](arkos_bot_api/) | 跨平台外部对战 SDK（HTTP REST、`--stdio` JSONL、配对镜像裁判 `match_runner`、终端人机 `cli_play`、模型自动下载校验） |
| [`scripts/play_local.py`](scripts/play_local.py) | 跨平台一键本地 Web UI 启动器（Linux / macOS / Windows，CUDA / ROCm / CPU，仅监听 `127.0.0.1`） |
| [`web-18793/`](web-18793/) | 纯本地版 Web UI（SvelteKit + Go + 可移植神经网络 Worker，自动路由 `Arkos 2.0` 与 `Arkos 1.9 Universal`，已去联机） |
| [`web-wasm/`](web-wasm/) | GitHub Pages 纯 Go WASM 离线网页版源码 |
| [`docs/`](docs/) & [`benchmarks/`](benchmarks/) | 模型卡、设计复盘、研发手记与完整原始评测归档 |

---

### 本地游玩（Linux / macOS / Windows）

启动器会自动从 GitHub Releases 下载并校验 SHA256 模型权重，原生支持 NVIDIA CUDA、AMD ROCm 与纯 CPU，无需手工修改路径。

#### 方式 A：一键启动完整本地 Web UI（仅监听 `127.0.0.1`）
需要 Python 3.10+（`torch`, `numpy`），首次使用 `--build` 自动编译需要 Rust (`cargo`)、Go 1.22+ 与 Node 18+：
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动下载校验 Arkos 2.0 + 1.9 Universal，编译并打开 http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*（无独立显卡可加 `--device cpu`；若仅需双人海洋轮抽 `Arkos 2.0`，可加 `--no-19`。）*

#### 方式 B：极简终端人机对战（免 Go、免 Node）
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..

python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```
*（如需 3–4 人或基础版，同样编译 `macro-search/v43-mp` 至 `pylibs/` 后传 `--model 1.9-universal --players 3 --ruleset base`。）*

---

### 跨引擎 AI 对战（`arkos_bot_api`）

支持任意语言编写的外部《方舟动物园》Bot（如 `collinfeng/ark-nova-ai` 或自研引擎）与 **`Arkos 2.0`** / **`Arkos 1.9 Universal`** 进行公平的**配对镜像赛**（仅暴露严格零泄漏的公开信息与本方手牌 JSON）：

```bash
# 模式 1：外部 Bot 暴露 POST /choose_action（模板见 arkos_bot_api/examples/example_external_bot_server.py）
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name my-bot \
  --deals 20 --ruleset marine --maps map0,plana,plan13

# 模式 2：在外部裁判框架中以 HTTP REST 或类 UCI/GTP --stdio 子进程调用 Arkos
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```
完整协议规范与动作编码说明见 **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**。

### 评测归档与致谢
- 如需查阅详细模型参数、留出集统计报告与消融实验原始 JSON，请参阅 **[`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md)**、[`docs/`](docs/) 与 [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/)。
- Web UI 所使用的参考卡面、整卡图片包、游戏图标与界面素材致谢 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（[Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)）与 [ark-nova-replay-analysis](https://github.com/th1rt3en/ark-nova-replay-analysis)。完整素材清单与许可声明见 [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) 与 [`third-party/`](third-party/)。

---

<a id="en"></a>
## English

> [Switch to 简体中文 ↑](#zh) · [Detailed Chinese Story & Guide (`README_ZH.md`)](README_ZH.md)

### Development Journey

Arkos evolved iteratively from an early Python rules prototype into a full Rust + PyTorch self-play and imperfect-information search stack:

1. **Early Prototype: Python Rules Oracle (`Arkos 1.0 → 1.6`)**  
   The project started with a complete Python implementation of Ark Nova (Base + Marine Worlds, [`oracle/python-marine-draft/`](oracle/python-marine-draft/)), capturing its intricate card interactions, hex-grid placement rules, and action drafting. Early neural prototypes (including the long-standing `Arkos 1.6 Universal` baseline) proved end-to-end feasibility, while also making clear that pure-Python simulation throughput was the main bottleneck for deep self-play and real-time search.
2. **Rust Engine Rewrite & The Specialist Era (`Arkos 1.8` & `MacroSearch`)**  
   To unlock orders-of-magnitude faster simulation, we rewrote the rules engine and feature encoders in Rust (`arknova-rs`) and locked bit-exact parity against the frozen Python oracle. That throughput enabled the **`Arkos 1.8`** lineup across 10 classic Marine Worlds maps — combining a general `Omni` base with dedicated per-map specialists (`Map*-Pro`). In parallel, we built **`MacroSearch`** with strict zero-leak public-information tracking and a dedicated observation-only value head (`V_obs`) to address hidden-information leakage and omniscient-opponent artifacts in determinized search.
3. **Expanding to All Player Counts & Rulesets (`Arkos 1.9 Universal`)**  
   To cover 3P/4P multiplayer as well as Base, Non-Draft, and Peaceful modes across all 25 maps without waiting for a ground-up redesign, we extended the seat encoding and trained a single unified universal checkpoint — **`Arkos 1.9 Universal`** — paired with **`MacroSearch v4.3-MP`**. It remains the companion model powering multiplayer and Base-game rooms in the local Web UI.
4. **Detours, Red-Team Audit & Unified 25-Map Flagship (`Arkos 2.0`)**  
   The vision for **`Arkos 2.0`** was to eliminate separate per-map specialists altogether: train **one unified model** across all 25 maps while breaking out of single-upgrade-path collapse. Reaching that goal took real course corrections. Early experiments with larger from-scratch MoE models and shallow post-trunk style conditioning (FiLM) ran into throughput regressions, one-sided strategic lock-in, and insufficient spatial differentiation during early-game building.  
   Following a thorough red-team code audit and ablation review, we converged on a clean, high-throughput unified Dense backbone (`M5-v4`) paired with `v19` map-family encoding (sharing structure between twin maps `1–8` and `1a–8a` while giving standalone expansion maps balanced coverage), multi-archetype online distillation to seed diverse strategic lines, large-scale PPO + PFSP self-play, and **`CRN-RGSC`** mid/endgame replay reinforcement to sharpen late-game play. On top of the frozen policy backbone, we trained calibrated zero-leak **`V_obs`** and **`Learned BeliefNet V1`** heads to infer opponent final-scoring cards and hidden-hand tendencies directly from public state, synced the final web-engine parity fixes, and retired `Arkos 1.8` in favor of `Arkos 2.0`.
5. **Open Tooling & Next Steps (`Arkos 2.1+`)**  
   To make Arkos easy to play and benchmark, we stripped remote networking from the local Web UI, shipped a cross-platform launcher, and built `arkos_bot_api` (HTTP REST, UCI/GTP-style `--stdio`, and paired mirror matches). Ongoing work explores richer conditioning architectures, history-aware belief modeling, and tighter search-training loops.

### Key Highlights

- **Dual-Model Coverage**:
  - **[`Arkos 2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)** — unified flagship for **2P Marine Worlds Action Draft across all 25 maps** (symmetric & asymmetric, with/without promos), pairing zero-leak `V_obs` with empirically locked **`MacroSearch v4.3 (C*_Uniform: tam=0, soft=2, dsc=True)`** (`Learned BeliefNet V1` retained as an opt-in research head).
  - **[`Arkos 1.9 Universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)** — universal companion covering **2P / 3P / 4P × Base & Marine Worlds × all 25 maps** (multi-ply 2P; 1-ply `v4.3-MP` for 3P/4P).
- **Full-Game Rules & Data Audit (Base + Marine Worlds + Promos)**: Cross-verified against printed cards, official Feuerland rulebooks/glossaries, and BGA developer rulings across Python, Rust 2P (`arknova-rs`), Rust 4P (`macro-search/v43-mp` & `arknova-rs-u19`), Go, and Web UI — fixing GitHub Issues **#2** (`#129` middle rock slot `4→3`, `#279` `wave=true`, `#482` `water=1`, `Map 2a` `(4,2)=water`) & **#3** (ordering Base university reputation vs map bonus), Reptile House capacity `7→5`, Promo `#282`, `#279` Underwater Tunnel water hexes, simultaneous reward ordering (`take_partner_zoo`, `place_building`, `project_reward_order`), and 16 Base sponsor immediates / map tokens.
- **Bilingual AI-Native Web UI + Full-Card Artwork Mode**:
  - **Live `zh-CN` / `en-US` Language Switch**: Covers lobby, live table, real-time AI coach & winrate curve, post-game K-line analysis, card library, and rules drills.
  - **3-Way Visual Card Style Toggle**: New localized **Card Art (`新版图片`)** mode bundling 707 local WebP images (all 299 cards in both Chinese & English including Marine projects `133–139`, Capybara `561`, Marine edition overrides, plus `50×2` localized action cards), alongside selectable **Classic (`原版样式`)** and **Vector (`自绘`)** styles with automatic fallback.
  - **Force Undo Across Irreversible Checkpoints**: In all-AI non-Exam rooms, roll back across irreversible card-reveal checkpoints or jump back to any valid replay node (strictly blocked in Exam mode; requires unanimous approval from all human opponents when human opponents are seated).
  - **12-Tier 4-Pillar De-Noised Post-Game Rating (`S+ / S / S- / A+ / A / A- / B+ / B / B- / C / D / F`)**: Continuous 0–100 rating combining Result (40%), Strategy (28%), Mistake Discipline (17%), and Game Control (15%), filtering draw RNG, `V_obs` jitter, and high-branching hex noise with a visual 4-pillar breakdown.
- **Bit-Exact Rust Rules Engine & Zero-Leak Search**: `arknova-rs` maintains bit-exact 0-diff parity with the Python oracle, combining public-event tracking, legal determinization, calibrated `V_obs`, and CUDA / ROCm HIP Graph acceleration.
- **Open Cross-Engine Arena**: Plug any external Ark Nova bot (Python, Rust, Go, C++, Node) into paired mirror matches via HTTP or `--stdio`.

---

### Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`arknova-rs/`](arknova-rs/) | Finalized `Arkos 2.0` Rust 25-map engine, PyO3 bindings, `CRN-RGSC` PPO trainer, `MacroSearch`, and `Learned BeliefNet V1` |
| [`arknova-rs-u19/`](arknova-rs-u19/) | `Arkos 1.9 Universal` (2P–4P × Base/Marine × 25-map) engine & multi-seat PPO trainer |
| [`macro-search/v43-mp/`](macro-search/v43-mp/) | `MacroSearch v4.3-MP` (2P–4P Universal) search engine & verification scripts |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | Frozen Python rules engine & card/map JSON definitions (Rust parity reference) |
| [`arkos_bot_api/`](arkos_bot_api/) | Cross-platform External Bot SDK (HTTP REST, `--stdio` JSONL, paired mirror Arena `match_runner`, CLI play, Releases auto-downloader) |
| [`scripts/play_local.py`](scripts/play_local.py) | Cross-platform one-command local Web UI launcher (Linux / macOS / Windows, CUDA / ROCm / CPU, `127.0.0.1` only) |
| [`web-18793/`](web-18793/) | Local-only Web UI (SvelteKit + Go + portable neural workers routing `Arkos 2.0` & `Arkos 1.9 Universal`, remote multiplayer removed) |
| [`web-wasm/`](web-wasm/) | Static GitHub Pages pure-Go WASM offline web build |
| [`docs/`](docs/) & [`benchmarks/`](benchmarks/) | Model cards, technical reports, design notes, and raw evaluation archives |

---

### Play Locally (Linux / macOS / Windows)

Checkpoints are automatically downloaded from GitHub Releases and verified with SHA256. Supports NVIDIA CUDA, AMD ROCm, and pure CPU out of the box.

#### Option A — Full Local Web UI (One Command, `127.0.0.1` only)
Requires Python 3.10+ (`torch`, `numpy`), plus Rust (`cargo`), Go 1.22+, and Node 18+ on first `--build`:
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# Auto-downloads & verifies Arkos 2.0 + 1.9 Universal, builds Rust/Go/Web UI, opens http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*(No GPU? Pass `--device cpu`. Playing 2P Marine Draft only? Pass `--no-19`.)*

#### Option B — Lightweight CLI Play (No Go / No Node Needed)
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..

python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```

---

### Cross-Engine AI Battles (`arkos_bot_api`)

Any third-party Ark Nova bot (e.g., `collinfeng/ark-nova-ai` or a custom engine) can play fair **paired mirror matches** against **`Arkos 2.0`** or **`Arkos 1.9 Universal`** using strictly zero-leak public + own-hand JSON observations:

```bash
# Mode 1: Expose POST /choose_action (template in arkos_bot_api/examples/example_external_bot_server.py)
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name my-bot \
  --deals 20 --ruleset marine --maps map0,plana,plan13

# Mode 2: Call Arkos from your own harness via HTTP REST or UCI/GTP-style --stdio
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```
Full JSON protocol specification and action-key format: **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**.

### Evaluation Archives & Acknowledgements
- Detailed model cards, training/search reports, and raw evaluation JSONs live in **[`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md)**, [`docs/`](docs/), and [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/).
- Reference card artwork, full-card WebP packs, game icons, and UI material atlases used in the Web UI are credited to [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) ([Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)) and [ark-nova-replay-analysis](https://github.com/th1rt3en/ark-nova-replay-analysis). See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`third-party/`](third-party/) for full manifests and notices.
