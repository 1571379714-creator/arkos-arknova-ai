# Arkos — Ark Nova AI & Interactive Web Table

### 《方舟动物园》（Ark Nova）AI 对弈与交互式网页桌面

<p align="center">
  <strong><a href="#zh">简体中文</a></strong> ·
  <strong><a href="#en">English</a></strong> ·
  <strong><a href="https://arknova.141777.xyz">在线试玩 / Online Play (arknova.141777.xyz)</a></strong> ·
  <a href="https://1571379714-creator.github.io/arkos-arknova-ai/">离线试玩 / Offline WASM</a> ·
  <a href="https://github.com/1571379714-creator/arkos-arknova-ai/releases">模型权重 / Releases</a> ·
  <a href="arkos_bot_api/PROTOCOL.md">对战协议 / Bot API</a> ·
  <a href="README_ZH.md">中文详尽操作手册</a>
</p>

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**）的开源 AI 与桌面网页端项目，完整支持**基础版 + 海洋世界扩展 + 推广卡**、**2–4 人全人数**以及**全部 25 张动物园地图**，内置实时 AI 教练、零信息泄漏胜率评估、跨节点强制撤回、赛后 K 线复盘，以及可对接外部 Bot 的对战协议。

**Arkos** is an open-source AI engine and interactive Web UI for **Ark Nova**, supporting **Base Game + Marine Worlds + Promo Packs**, **2–4 players**, and **all 25 zoo maps**, complete with a live AI coach, zero-leak winrate evaluation, force undo, post-game K-line review, and an open bot arena protocol.

---

## 快速入口 / Quick Entry

| 使用方式 / Option | 入口 / Command | 特点与适用场景 / Best For |
| :--- | :--- | :--- |
| **在线试玩（推荐）**<br>Online Play (Recommended) | **[https://arknova.141777.xyz](https://arknova.141777.xyz)** | 浏览器直接打开，免安装体验完整版 Web UI、神经网络 AI、实时教练、强制撤回与赛后复盘。 |
| **纯静态离线版**<br>Pure-Static Offline WASM | **[GitHub Pages Demo](https://1571379714-creator.github.io/arkos-arknova-ai/)** | 纯前端 WebAssembly 运行，免服务器、免下载模型，内置轻量启发式 AI（`Arkos-H2`，适合断网休闲练手），支持全 25 图。 |
| **本地一键启动**<br>Local Full Web UI | `python scripts/play_local.py --device auto --port 18793 --build` | 在自己电脑上运行完整本地网页端与 **Arkos 2.2（1.80B 专精 + Universal 600M）** 神经网络模型，仅监听 `127.0.0.1`，支持 NVIDIA / AMD GPU 与纯 CPU。 |

> 想查阅 **Arkos 2.2 模型卡与评测报告**，请参阅 [`docs/models/arkos-2.2/MODEL_CARD.md`](docs/models/arkos-2.2/MODEL_CARD.md) 与 [`benchmarks/`](benchmarks/)；完整模型权重托管在 **[GitHub Releases (`arkos-2.2`)](https://github.com/1571379714-creator/arkos-arknova-ai/releases)**。

---

<a id="zh"></a>
## 简体中文：前端操作指南与常见问题

> [切换至 English ↓](#en) · [查看更详细的中文图文操作手册 (`README_ZH.md`)](README_ZH.md)

### 一、前端界面怎么玩（从开局到复盘）

#### 1. 进入大厅与快速开局
打开网页进入 `/play` 大厅后，有两种开局方式：
- **一键 AI 陪练（最省心）**：在页面顶部选择你习惯的**教学模式**（胜率评测 / 随行教练 / 按需点拨 / 实战考核），再直接点击卡片（如「2P 海洋轮抽 · 教练陪练」「BGA 10 图池 · 异图专项」「基础版上手」），系统会自动建房、安排 AI 并立刻开局。
- **自定义房间（自由配规则）**：在右侧「房间设置」里可以自由配置：
  - **人数与版本**：2–4 人、基础版或海洋世界、海洋行动卡轮抽或基础五张卡；
  - **推广卡与互动**：可单独勾选「游戏厅」「水豚与宣传团队」推广卡，支持标准互动或和平模式；
  - **地图安排**：支持全 25 张地图各席自选，或开启「随机地图池」（可设是否允许重复地图）；
  - **AI 思考深度与算力**：GPU 空闲时默认自动开启 **`high`（快速搜索档，兼顾强度与速度）**；切到纯 CPU 或 GPU 忙碌时会自动回落到 `low`（即时直出）防卡顿，你随时可以手动调高或调低；
  - **本机多席热座（Hotseat）**：左侧身份卡切到「本机多席」即可在同一浏览器里自己切换不同席位操作，适合多人同屏或残局摆谱。
  - 点击「创建本地人机房间」后，在中央牌桌给空席点「安排机器人」，全部就位后点击「开始对局」。

#### 2. 对局桌面核心操作
- **出牌与行动**：
  - 点击底部 5 张行动卡发起对应行动（建造、动物、卡牌、协会、赞助商），或改取 X 标记；需要加 X 提升强度时在行动确认区增减 X 即可。
  - 建造时按提示选择建筑尺寸并在版图高亮六边形格上点击放置；打出动物/赞助商时会自动筛出当前合法的饲养区或费用修正项。
  - 多个珊瑚礁效果、地图放置奖励或保护项目奖励同时触发时，会弹出顺序选择框，按你想结算的先后顺序依次点击即可。
- **顶栏常用工具**：
  - **卡面样式**：一键切换 **「新版图片」**（高清完整卡面）、**「原版样式」** 与 **「自绘」** 三种视觉风格；
  - **中英文切换**：点击顶栏 `中文 / EN` 实时切换全界面、卡牌名与教练说明语言；
  - **牌库与资料页**：顶部菜单可进入 **卡牌图鉴（`/cards`）**、**规则牌表（`/table`）** 与 **规则演练场（`/exercises`）**，随时查卡不打断对局；
  - **对局中途调 AI 难度**：顶栏可直接实时切换机器人思考深度（`low` / `medium` / `high` / `max` / `ultra`）与算力模式，下一手立即生效。

#### 3. 撤回与强制撤回
- **常规撤回（撤回上一步 / 重置当前回合）**：在未触发抽牌、翻牌等新未知信息前，可随时免费撤回。
- **强制撤回（跨不可撤回节点）**：
  - 当对手**全为 AI 且未开启实战考核模式**时，即使已经翻开新牌或跨过抽牌节点，也能点击顶栏「强制撤回」，或在历史回放条上选中任意历史局面点击「强制撤回到此局面」直接回退重打；
  - 若开启了**实战考核模式**，强制撤回会被锁定，确保考核对局完整有效；
  - 若房间内包含**真人对手**，发起强制撤回会向对方弹出审批横幅，需**全体真人对手一致同意**后才会执行回退，任一方拒绝或发起人取消均立即中止。

#### 4. 右侧 AI 教练与 4 种辅助模式
右侧「Arkos AI 教练」面板支持随时切换 4 种模式：
- **📈 胜率评测（默认推荐 · 无剧透）**：不提前剧透 AI 下一步怎么走，而是在你走完每步后自动更新实时胜率曲线与该步评价；
- **随行教练**：轮到你时自动展示 AI 推荐候选、策略概率与搜索胜率，并在桌面高亮提示；
- **按需点拨**：平时完全安静，拿不准时手动点一下「获取提示」再看建议；
- **实战考核**：局中完全隐藏提示、胜率与强制撤回，让你零干扰打完一整局，终局后自动解锁完整复盘。

#### 5. 赛后复盘与存档管理
- **终局复盘（点击顶栏「赛后评价」）**：
  - 展示 **12 档评级（`S+ / S / S- / A+ / A / A- / B+ / B / B- / C / D / F`）** 与四维得分拆解（实战成果、战略决策、失误控制、局势掌控）；
  - 提供**回合胜率 K 线图**、阶段走势拆解与关键转折点列表；**直接点击 K 线任意回合或转折点，即可瞬间跳转到该步回放桌面**，对照 AI 推荐方案研究复盘。
- **存档续玩与导出**：
  - 大厅底部的「服务器存档」会保留所有本地房间，随时点击「打开」即可断点续玩或回顾终局；
  - 对局结束后支持一键导出完整 JSON 复盘文件（对局进行中禁止导出，防止提前看到牌库顺位和对手暗牌）。

---

### 二、常见问题 Q&A

**Q1：为什么我感觉 AI 变弱了，或者残局偶尔走得不够深？**  
先检查顶栏的**「机器人思考深度」**是不是停留在 `low`（无搜索直出）。`low` 只用单步神经网络直觉出牌，不会做多回合搜索算杀；在 GPU 模式下把深度设为 **`high`（默认推荐）**、`max` 或 `ultra` 后，AI 会开启完整的公共信息多回合搜索，残局控节奏与收官精度会明显提升。

**Q2：没有独立显卡能玩吗？GPU 和纯 CPU 体验差别大吗？**  
完全能玩。没有独立显卡或显卡被占用时，界面会自动切换为纯 CPU 模式：
- 纯 CPU 下 `low` 是毫秒级出牌，`medium` 约需一两秒，日常游玩很流畅；
- 如果有 NVIDIA（CUDA）或 AMD（ROCm）独显，`high` 档通常不到 1 秒一步，`ultra` 档也只需 1–2 秒，几乎无等待感。

**Q3：为什么有时后期没怎么摸牌，胜率曲线还是会出现较大跳变？**  
AI 的胜率评估严格遵守**零信息泄漏**（不会偷看对手暗手牌与暗终局计分卡）。当中后期某一步打出高额终局联动（例如触发满额终局计分卡、支持高档位保护项目或关键动物连锁）改变了终局结算预期时，胜率就会随这一手大幅重估。目前残局已加入零泄密推演校准；如果你想在对局中看到最准确的局面判断，也可以把右侧教练深度调至 `high` 以上查看搜索估值。

**Q4：在线版（`arknova.141777.xyz`）、离线 WASM 版和本地运行版有什么区别？**
- **在线版（`arknova.141777.xyz`）**：免安装、免配环境，浏览器打开直接用完整神经网络 AI、实时教练与赛后复盘；
- **离线 WASM 版（GitHub Pages）**：纯浏览器本地运行，不依赖任何后端，断网也能玩完整 25 图规则，内置启发式 AI（不含大模型神经网络）；
- **本地运行版（`scripts/play_local.py`）**：把完整神经网络与网页端跑在自己电脑上，数据全留本地，适合长期离线刷题、自定义参数或外接第三方 Bot 对战。

**Q5：为什么有时候点不了「强制撤回」，或者存档按钮显示「终局可导」？**
- **无法强制撤回**：最常见原因是当前处于**「实战考核」**模式（系统会锁定强制撤回防作弊），在右侧教练面板切换为其他模式即可；如果对手里有真人，则需要等所有真人对手在横幅里点击「同意」。
- **存档显示「终局可导」**：为了避免玩家在未完局时通过导出的 JSON 提前看到牌库顺序与对手暗牌，导出功能只在对局结束后自动解锁。

**Q6：支持 3–4 人、基础版或推广卡吗？需要手动切换 AI 模型吗？**  
全部支持，且**无需手动切换模型**。前端和后端会自动根据你的房间规则路由：标准 2 人海洋世界轮抽（全 25 图、含推广卡）自动启用 **Arkos 2.2（1.80B 双人旗舰）+ MacroSearch v10**；3–4 人局以及基础版、非轮抽、和平模式自动启用 **Arkos 2.2 Universal（600M 全人数通用模型）+ MacroSearch v10 / v10-MP**。

**Q7：本地启动时遇到没检测到 GPU、端口被占用或编译报错怎么办？**
- **强制纯 CPU 运行**：加上 `--device cpu` 即可跳过显卡检测；
- **端口冲突**：默认使用 `18793`，被占用时传 `--port 18794` 换个端口；
- **首次 `--build` 环境要求**：需要 Python 3.10+（安装 `torch`、`numpy`）、Rust（`cargo`）、Go 1.22+ 和 Node 18+；如果只想轻量级在终端和 AI 下棋（不想装 Go 和 Node），直接用下方的「极简终端对战」即可。

---

### 三、本地启动与开发者接入

#### 方式 A：一键启动完整本地 Web UI（Linux / macOS / Windows）
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动从 Releases 下载并校验 Arkos 2.2 + 2.2 Universal 权重，编译并打开 http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*（无独显可加 `--device cpu`；若只玩 2P 海洋轮抽可加 `--no-universal`。）*

#### 方式 B：极简终端人机对战（免 Go、免 Node）
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..

python -m arkos_bot_api.cli_play --model 2.2 --preset high --maps map0,plana
```

#### 方式 C：第三方外部 Bot 跨引擎对战（`arkos_bot_api`）
支持任意语言编写的《方舟动物园》Bot 通过 HTTP REST 或 `--stdio` 与 Arkos 进行公平配对镜像赛，协议详情见 [`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)：
```bash
python -m arkos_bot_api.match_runner \
  --arkos-model 2.2 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name my-bot \
  --deals 20 --ruleset marine --maps map0,plana,plan13
```

#### 仓库结构速览
| 目录 / 文件 | 用途 |
| :--- | :--- |
| [`web-18793/`](web-18793/) | 本地版 Web UI（SvelteKit 前端 + Go 后端 + Python/Rust 推理桥接） |
| [`web-wasm/`](web-wasm/) | GitHub Pages 纯静态离线 Go WASM 网页版（`Arkos-H2` 轻量启发式） |
| [`scripts/play_local.py`](scripts/play_local.py) | 跨平台本地一键启动与权重自动下载校验脚本 |
| [`arknova-rs/`](arknova-rs/) & [`arknova-rs-u22/`](arknova-rs-u22/) | **Arkos 2.2 (1.80B)** 与 **Arkos 2.2 Universal (600M)** Rust 引擎、`enc_v21/v21u` 与 `MacroSearch v10/v10-MP` |
| [`arknova-rs-u19/`](arknova-rs-u19/) & [`macro-search/`](macro-search/) | 历史 `Arkos 1.9 Universal` 兼容引擎与搜索归档 |
| [`oracle/python-marine-draft/`](oracle/python-marine-draft/) | 冻结 Python 规则基准与卡牌/地图定义 |
| [`arkos_bot_api/`](arkos_bot_api/) | 外部 Bot 对战 SDK（HTTP / `--stdio` / 配对裁判机 / CLI） |
| [`docs/`](docs/) & [`benchmarks/`](benchmarks/) | 模型卡（含 [`Arkos 2.2 Model Card`](docs/models/arkos-2.2/MODEL_CARD.md)）、技术说明与离线评测归档 |

---

<a id="en"></a>
## English: Web UI User Guide & FAQ

> [Switch to 简体中文 ↑](#zh) · [Detailed Chinese Manual (`README_ZH.md`)](README_ZH.md)

### 1. How to Use the Web UI (From Lobby to Post-Game Review)

#### Getting Started & Creating a Match
Open `/play` and choose between two ways to start:
- **Quick AI Practice (1-Click)**: Pick your preferred **Coach Mode** at the top (`Winrate`, `Live Coach`, `On Demand`, or `Exam`), then click any preset card (e.g., *2P Marine Draft*, *BGA 10-Map Pool*, or *Base Game*). The app creates the room, seats the AI, and starts immediately.
- **Custom Room Settings**: Use the right-hand **Room Settings** panel to configure:
  - **Players & Edition**: 2–4 players, Base Game or Marine Worlds, Action Draft or Base 5 Action Cards;
  - **Promo Packs & Interaction**: Toggle *Arcade* and *Capybara & Promo*, Standard or Peaceful mode;
  - **Maps**: Choose any of the 25 maps per seat, or configure a Random Map Pool;
  - **Bot Depth & Compute**: When a GPU is available, custom rooms automatically default to **`high` (fast search)** for strong real-time play, and automatically fall back to `low` on CPU-only setups to keep moves responsive. You can override depth or compute anytime before or during a match;
  - **Hotseat Mode**: Switch to *Hotseat* on the left panel to play multiple seats locally in the same browser.

#### Playing at the Table
- **Actions & Chain Resolution**: Click any of the 5 action cards at the bottom to act (or take an X-token). Legal enclosures, placements, and modifiers are highlighted automatically. When multiple reef, map, or project rewards trigger simultaneously, resolve them in any order via the prompt.
- **Top Bar Controls**:
  - **Card Visual Style**: Toggle between **Card Art** (full artwork), **Classic**, and **Vector** styles;
  - **Live Language Switch**: Toggle `中文 / EN` anytime across the whole UI and card text;
  - **Reference Pages**: Browse `/cards` (Card Library), `/table` (Rules Reference), and `/exercises` (Rules Sandbox);
  - **Live Bot Controls**: Adjust Bot Thinking Depth (`low` / `medium` / `high` / `max` / `ultra`) or Compute Mode mid-game—changes take effect on the next bot move.

#### Undo & Force Undo
- **Standard Undo**: Roll back actions within your current turn before any hidden cards are revealed.
- **Force Undo (Across Irreversible Checkpoints)**:
  - In **all-AI, non-Exam** rooms, use **Force Undo** in the top bar (or jump to any point in the replay slider and click **Force Undo to Here**) to roll back even across card draws or deck reveals;
  - In **Exam mode**, Force Undo is locked to preserve fair grading;
  - When **human opponents** are seated, Force Undo opens a live consent banner requiring unanimous approval from all human opponents before rolling back.

#### Live AI Coach Modes (Right Sidebar)
- **📈 Winrate (Recommended · Spoiler-Free)**: Hides next-move hints and evaluates your winrate change after each move;
- **Live Coach**: Automatically displays top AI recommendations, policy probabilities, and search winrates on your turn;
- **On Demand**: Stays quiet until you manually click for a hint;
- **Exam**: Hides hints, winrate, and Force Undo during the match, unlocking full analysis once the game ends.

#### Post-Game Review & Saved Games
- **12-Tier Post-Game Review**: Click **Post-Game Review** after a match to inspect your grade (**`S+` down to `F`**), 4-pillar score breakdown (*Result*, *Strategy*, *Discipline*, *Game Control*), **turn-by-turn winrate K-line chart**, and key turning points. **Click any candle on the K-line or any key moment to jump the board directly to that turn for replay.**
- **Saved Games**: Resume unfinished matches or revisit finished games from **Saved Games** at the bottom of the lobby. Full JSON export unlocks automatically once a match ends (disabled mid-game to prevent leaking hidden cards or deck order).

---

### 2. Frequently Asked Questions (FAQ)

**Q: Why did the AI feel weaker than expected or miss a late-game tactic?**  
Check the **Bot Thinking Depth** selector in the top bar. If it is set to `low`, the AI uses 0-sim direct policy inference without multi-turn search. Custom rooms now default to **`high`** whenever a GPU is available, and you can switch to `high`, `max`, or `ultra` anytime mid-game for stronger endgame calculation.

**Q: Can I play without a dedicated GPU?**  
Yes. On CPU-only machines, the UI automatically selects CPU mode: `low` responds in milliseconds and `medium` takes roughly 1–2 seconds per move. With a CUDA or ROCm GPU, `high` typically finishes in under a second per move.

**Q: Why can the winrate chart jump late in the game even without card draws?**  
Winrate estimation is strictly **zero-leak** (it never peeks at opponent hidden hands or hidden final-scoring cards). When a big late-game combo—such as a high-tier conservation project or heavy final-scoring synergy—lands, the evaluation updates sharply. Endgame positions now use zero-leak determinized rollouts to smooth late-game accuracy, and you can also set Coach Depth to `high` or higher for full search evaluations.

**Q: What is the difference between `arknova.141777.xyz`, the GitHub Pages WASM demo, and running locally?**
- **`arknova.141777.xyz`**: Zero-setup online access to the full neural AI, live coach, and post-game review;
- **GitHub Pages WASM Demo**: Runs 100% offline in your browser with a lightweight Go heuristic AI and zero backend;
- **Local Launcher (`scripts/play_local.py`)**: Runs the full neural models and Web UI locally on `127.0.0.1`, ideal for offline training, custom tuning, or external bot matches.

**Q: Why is Force Undo disabled, or why can't I export a save mid-game?**  
Force Undo is locked during **Exam mode** (switch to another coach mode in the right sidebar to unlock it) and requires unanimous opponent consent if human opponents are seated. Save JSON export unlocks only after a game finishes so hidden cards and deck order are never leaked mid-match.

**Q: Are 3–4 player games, Base Game, and Promo Packs supported? Do I need to pick a model manually?**  
All of them are supported automatically. Standard 2P Marine Worlds Action Draft (all 25 maps, with or without promos) routes to **Arkos 2.2 (1.80B) + MacroSearch v10**, while 3P/4P, Base, Non-Draft, and Peaceful rooms automatically route to **Arkos 2.2 Universal (600M) + MacroSearch v10 / v10-MP**.

**Q: Local launch fails to find a GPU or hits a port conflict—how do I fix it?**  
Pass `--device cpu` to skip GPU detection, or `--port 18794` if port `18793` is busy. First-time `--build` requires Python 3.10+ (`torch`, `numpy`), Rust (`cargo`), Go 1.22+, and Node 18+. For a lightweight terminal match without Go or Node, use `python -m arkos_bot_api.cli_play`.

---

### 3. Local Setup & External Bot Arena

```bash
# Option A: Full Local Web UI (Linux / macOS / Windows, 127.0.0.1 only)
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy
python scripts/play_local.py --device auto --port 18793 --build

# Option B: Lightweight CLI Play (no Go / Node required)
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so   # Windows: copy target\release\arknova_rs.dll py_ext\arknova_rs.pyd
cd ..
python -m arkos_bot_api.cli_play --model 2.2 --preset high --maps map0,plana
```

For connecting third-party Ark Nova bots via HTTP REST or `--stdio`, see **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**.

### Acknowledgements
- Card artwork, game icons, and UI visual assets are credited to [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) ([Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)) and [ark-nova-replay-analysis](https://github.com/th1rt3en/ark-nova-replay-analysis). See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`third-party/`](third-party/) for full notices.
