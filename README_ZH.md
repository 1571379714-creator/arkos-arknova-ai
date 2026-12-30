# Arkos ——《方舟动物园》（Ark Nova）强化学习与搜索系统

[双语首页 README](README.md) | **中文完整介绍与发展历程**

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，涵盖基础版 Base 与海洋世界扩展 Marine Worlds、**2–4 人全人数**、**全部 25 张地图**）的开源 AI 系统，包含位级一致的 Rust 规则引擎（`arknova-rs`）、自博弈强化学习双旗舰模型（**`Arkos 2.0`** 与 **`Arkos 1.9 Universal`**）、零信息泄漏搜索器（**`MacroSearch`** + **`Learned BeliefNet`**）、去联机本地 Web UI，以及面向第三方 Bot 的跨引擎对战协议（`arkos_bot_api`）。

> **在线试玩（推荐 · 完整神经网络对弈与复盘）**：**https://arknova.141777.xyz**  
> *(浏览器直接打开 [arknova.141777.xyz](https://arknova.141777.xyz) 即可免部署体验完整版《方舟动物园》Web UI、神经网络 AI 对弈、实时教练、强制撤回与 12 档赛后复盘；即将接入上线，如接入维护期间暂时无法访问，可先使用下方纯静态离线 WASM 版或按本地指南运行。)*

> **纯静态离线试玩（GitHub Pages · 离线 WASM 版）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(纯静态离线 WebAssembly 网页版，免部署、免下载权重、无远程联机，内置 Go WASM 启发式 AI；如需在本机满血运行 `Arkos 2.0` 与 `Arkos 1.9 Universal` 神经网络界面，见下方本地启动说明与 [`web-18793/`](web-18793/)。)*

> **模型权重与评测归档**：所有正式权重均托管在 [GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)；如需查阅详细模型卡、实验报告与留出集原始 JSON，请参阅 [`docs/models/arkos-2.0/MODEL_CARD.md`](docs/models/arkos-2.0/MODEL_CARD.md)、[`docs/`](docs/) 与 [`benchmarks/arkos-2.0/`](benchmarks/arkos-2.0/)。

---

## 一、项目发展历程

### 1. 起点：Python 规则真值与早期原型（`Arkos 1.0 → 1.6`）
《方舟动物园》拥有数百张异能各异的卡牌、复杂的六边形地形拼图、多步连锁触发以及不完全信息博弈结构，想要训练 AI 的第一道门槛就是写出一套不出错的规则引擎。项目最初以纯 Python 完成了基础版与《海洋世界》扩展的完整规则建模（现冻结保存在 [`oracle/python-marine-draft/`](oracle/python-marine-draft/)），并在此基础上跑通了早期的强化学习模型（如后来长期作为多人数参照基线的 `Arkos 1.6 Universal`）。  
随着实验推进，纯 Python 模拟的吞吐天花板很快显现——既撑不起十亿级决策规模的长程自博弈，也难以在有限时间内展开深层公共信息搜索。

### 2. Rust 位级重构与单图专精时代（`Arkos 1.8`）
为了打破算力与模拟吞吐瓶颈，团队将整套规则引擎和神经网络输入编码用 Rust 重写为 `arknova-rs`，并以冻结 Python 引擎作为权威真值逐手做一致性校验。吞吐跃迁后，项目迎来了 **`Arkos 1.8`** 阶段：
- 以 10 张经典海洋轮抽地图（`map0 / plana / plan1a–8a`）为主战场，先后训练出 10 图通用底座 `Omni` 以及 10 张独立的单图专精模型 `Map*-Pro`；
- 同期在搜索端攻克了不完全信息决定化搜索中的若干关键难题，逐步成型为 **`MacroSearch v4.3`**——包括公开事件追踪（确保重采样世界绝不泄漏任何暗信息）、独立校准的零泄漏公共价值头 `V_obs`、抑制决定化“全知对手幻觉”的 `piKL` 软化对手响应，以及原生 CUDA / ROCm HIP Graph 加速。

这一阶段也让我们看清了旧路线的局限：一方面，十几个模型各自为政维护成本高，且旧网络容量在多图混训时容易捉襟见肘；另一方面，纯自博弈在无干预下极易收敛并锁死在单一升级路径（例如长期只围绕 `Build II` 展开），距离“理解全部 25 张地图、自然驾驭多流派”的目标还有明显距离。

### 3. 全人数与全规则补齐（`Arkos 1.9 Universal`）
在实际游玩中，玩家不仅会打双人海洋轮抽，还会玩 3–4 人对局以及基础版、非轮抽、和平模式等规则变体。为了把这套能力完整带到前端，我们在成熟底座上扩展了多座位编码与规则开关，采用混合排名零和信号训练出单文件通用模型 **`Arkos 1.9 Universal`**，并配套开发了支持多人对局的 **`MacroSearch v4.3-MP`**。至今它仍是本地 Web UI 中负责多人局和基础版模式的主力引擎。

### 4. 走过弯路、红队复盘与最终定型（`Arkos 2.0`）
启动 **`Arkos 2.0`** 时，团队定下了清晰目标：**取消单图专精，用单一统一模型覆盖全部 25 张动物园地图，并自然打开多样化战术流派**。研发过程并非一帆风顺，反而是几次关键踩坑促成了最终的突破：
- **早期尝试的教训**：最早的 2.0 原型试图从零直接训练更大参数的 MoE 架构，同时也测试过在策略主干末端叠加轻量风格条件化（post-trunk FiLM）。结果发现，轻量末端调制无法真正分化前十回合的六边形建造空间特征，而超大 MoE 不仅拖慢了训练吞吐，还在经典地图上落后于前代，甚至滑向另一端的单流派锁死与中后期数值不稳定。
- **架构收敛与训练管线重塑**：经过跨线源码级红队审计与逐项消融，团队果断回归精炼高效的 **`M5-v4` 统一 Dense 架构**，并组合了四步核心流程：
  1. **`v19` 地图家族解耦与均衡采样**：把原版 `1–8` 与 A 面 `1a–8a` 建模为共享机制的双生家族，同时确保 7 张机制独特的扩展/锦标赛图获得充足训练配额；
  2. **多流派在线蒸馏热启**：在早期融合不同升级倾向的教师策略，避免模型过早陷入单一路径盆地；
  3. **大规模 PPO + PFSP 与 `CRN-RGSC` 中残局强化**：在长程自博弈后期，将常规开局对局与中残局高后悔关键帧重开训练混合，有效突破了纯 PPO 后期的收敛平台；
  4. **零泄漏多头与学习型信念网络（`Learned BeliefNet V1`）**：在不改动任何策略权重的前提下，独立校准了公共观测价值头 `V_obs` 与信念推断头，让搜索器能够根据公开场面与对手行为直接推断对方终局计分卡与暗手牌倾向，不再依赖纯均匀随机补牌。
- **收口上线**：补齐 Rust 引擎与 Web 规则引擎的最后几处一致性细节后，`Arkos 2.0` 正式取代 `Arkos 1.8` 成为双人海洋轮抽全 25 图旗舰。

### 5. 开源本地化、全规则审计与双语卡面升级（`Arkos 2.0+`）
我们希望 Arkos 既是一份可复现的研究记录，也是一个普通玩家和 AI 爱好者拿来就能玩的工具：
- **本地安全与跨平台**：本地 Web UI 已彻底移除远程联机与换设备转移逻辑，仅在 `127.0.0.1` 运行（经反代/Host 伪造与 CORS 安全加固），原生支持 Linux / macOS / Windows（GPU 与纯 CPU 均可）；
- **全游戏规则与数据权威审计**：对照实体卡面、官方规则书/术语表与 BGA 裁定，跨 Python / Rust 2P / Rust 4P / Go / Web 五端同步修复 Issue #2（`129`、`279`、`482`、`Map 2a`）、Issue #3（基础大学声望与地图格奖励同时排序）、爬行馆容量 `7→5`、推广卡 `#282`、海底隧道水域地形、同时奖励排序与基础版 16 张赞助商即时效果，并锁定经实证验证的 `C*_Uniform` 搜索默认配置（`Learned BeliefNet V1` 保留为可选研究头）；
- **双语 AI 原生 Web UI 与完整卡面图片模式**：支持顶栏 `zh-CN` / `en-US` 实时切换，内置实时 AI 教练、胜率曲线、跨不可撤回节点强制撤回（全 AI 非考核直撤 / 真人对手一致同意审批）与 **12 档四维去噪赛后 K 线复盘（`S+` 至 `F`）**，并接入完整双语 **「新版图片 / Card Art」** 卡面模式（707 张 WebP 覆盖全部 299 张中英文卡含海洋项目 `133–139`、水豚 `561` 及行动卡），同时保留 **「原版样式 / Classic」** 与 **「自绘 / Vector」** 可选；
- 同步开放了语言无关的 **`arkos_bot_api`**，方便其他《方舟动物园》AI 开发者直接与 Arkos 进行公平的配对镜像赛。

---

## 二、现役模型分工与设计原则

| 模型家族 | 适用范围 | 核心定位 |
| :--- | :--- | :--- |
| **[`Arkos 2.0`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-2.0)** | **2P 海洋世界动作轮抽 · 全 25 图**（对称/异图、含推广包） | 主力旗舰：统一 Dense 底座 + `MacroSearch v4.3 (C*_Uniform)` + 零泄漏 `V_obs`（可选 `Learned BeliefNet V1`） |
| **[`Arkos 1.9 Universal`](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)** | **2P / 3P / 4P · 基础版 & 海洋世界（轮抽/非轮抽/和平）· 全 25 图** | 全能搭档：承接多人局与基础/非轮抽/和平房间，配套 `MacroSearch v4.3`（2P）/ `v4.3-MP`（3P/4P 1-ply） |

贯穿整个项目的三条工程原则：
- **规则位级一致**：Rust 引擎与冻结 Python 规则基准严格对齐，确保训练、搜索与人机对局遵循同一套规则真值；
- **严格零暗信息泄漏**：外部对弈、局面评估与信念推断绝不读取对手暗手牌、牌库顺位或暗终局卡，搜索树内部仅在合法重采样后的假设世界里推演；
- **开箱即用与可复现**：模型权重通过 GitHub Releases 自动下载并校验 SHA256，评测脚本、模型卡与原始日志按版本归档在仓库中。

---

## 三、本地下载运行与第三方引擎对战

### 1. 一键启动完整本地 Web UI（跨平台 Linux / macOS / Windows，CUDA / ROCm / CPU）
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动从 Releases 下载并校验 Arkos 2.0 + 1.9 Universal，编译 Rust/Go/前端，打开 http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```
*（无独立显卡可加 `--device cpu`；若仅需双人海洋轮抽 `Arkos 2.0`，可加 `--no-19`。）*

### 2. 极简终端人机对战（免 Go、免 Node）
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so
cd ..

python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```

### 3. 第三方引擎跨引擎对战（`arkos_bot_api`）
完整协议与动作编码见 **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**：
```bash
# 模式 1：外部 Bot 暴露 POST /choose_action 接入 Arkos 配对镜像裁判机
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name my-bot --deals 20 --maps map0,plana,plan13

# 模式 2：将 Arkos 2.0 作为 HTTP REST 或 --stdio (类 UCI/GTP) 引擎接入外部裁判机
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```

---

## 致谢与素材署名
- 静态网页版及本地 UI 的参考卡面、双语整卡图片包、游戏图标与组件素材源自 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（[Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)）与 [ark-nova-replay-analysis](https://github.com/th1rt3en/ark-nova-replay-analysis)，完整清单与许可声明见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) 与 [third-party/](third-party/)。
