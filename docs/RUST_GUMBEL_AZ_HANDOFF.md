# Ark Nova 路线 B（Rust 核心引擎 + 宏回合 Gumbel AlphaZero）交接文档

> 生成时间：2026-12-05
> 战略决策：**暂停纯无搜索 PPO 开发，切换至路线 B——用 Rust 重写高速规则与搜索内核，构建 0 人类牌谱依赖的 Gumbel AlphaZero + KataGo 辅助目标训练系统，冲击 BGA 500+ Elo（2p Marine Worlds + Draft + Promo）。**
> 当前后台状态：所有训练进程、云端实例（AutoDL / Colab）及本地监控进程均已停止；请**严禁触碰端口 `8787` 与 `18793`**。

---

## 1. 项目背景与前期实证总结（避免重复踩坑）

### 1.1 为什么从 PPO 转向「路线 B」
前期已完成 Phase 0 v17 + B2（解耦层次建造熵 `--build-entropy-intra-scale 0.15`）+ True Combo #3 速度引擎，并在单图 `map0`（2p Marine Worlds + Draft + Promo）上训出目前最强 PPO 冠军 **`ema_286M.pt`**（对旧 20M 基线 `ema_289M_v16` 胜率 `94.0% / +28.86 VP`，对旧单图专精 `spec_map0_v16` 胜率 `~81%`，均局 `34.81 turns`）。

但通过 **423M 从零复现实验** 与 **Combo #4 搜索严格消融（`N = 100` 对称发牌）**，已实证纯无搜索 PPO 在 Ark Nova 上存在三大结构瓶颈：
1. **无前瞻局部最优锁**：即使完全无偏 B2 跑满 405M，纯自博弈仍锁定在 `~8.2–9.7` 亭子、`0%` 五格建筑（`enc5 / aviary / reptile / lg_aqua`）、`0%` 赞助 II；且熵一旦跌破 `~0.44`（`ew < 0.007`），策略探索彻底冻结（`u=4400 → 6000` 1,600 次更新零进步）。
2. **中盘 Critic 估值噪声过大**：标量 MSE 价值头长期卡在 `v_corr ≈ 0.54`。修复隐藏信息泄漏后，推理期纯中盘树搜索 `SearchOnly` 对阵 `Greedy` 实测仅 **`50W-50L (50.0%, +0.81 ± 2.17 VP, p=1.0)`** 且 Python 深拷贝慢到 **`97.6s/局`**。
3. **搜索在估值准确时已被证明有效**：基于精确终局算分（`projected_final_vps`）的 **`EndgameOnlyPolicyBot`** 在零信息泄漏前提下，对阵 `Greedy` 实测 **`54W-44L-2T (55.0%, ~+35 Elo)`**，配对分差 **`+1.80 ± 0.58 VP (t = +3.12, p = 0.003)`**，仅覆盖 `3.28` 步/局、`22.8s/局`。
4. **BGA 人类牌谱不可用**：全网核查 GitHub / HuggingFace / Kaggle / Reddit / BGG 无公开可用的 Ark Nova 原始牌谱数据集，且 BGA 服务条款禁止自动化批量抓取。

**核心结论**：零外部数据下真正能打破局部最优、学会提前 3–5 回合攒钱/卡休息/五格建筑 combo、把中盘价值精度推上 `0.70+` 的最高上限路线，就是 **Rust 高速核心引擎（解决克隆与模拟慢 50× 的问题）+ Gumbel AlphaZero（16–32 sims/步即可单调提升策略）+ HL-Gauss 分布式价值头 + KataGo 稠密辅助监督**。

---

## 2. 本地硬件与已实测算力基线（可 100% 本地闭环完成）

> **重要事实**：路线 B **不需要租大厂云卡**，本地机器完全跑得动，且大 batch GPU 推理 + 16 核 Rust 并发树搜索正好能吃满整机。

| 组件 | 实测规格 | 说明 |
| :--- | :--- | :--- |
| **CPU** | **AMD Ryzen 9 7950X（16 物理大核 / 32 线程，高频 Zen 4）** | 实测 Python+Cython 单核 **`5,678 dec/s`**，`ShmVecEnv 28w×16g` **`37,896 dec/s`**（达 AutoDL 25 核 Xeon 8470Q 的 81%） |
| **GPU** | **AMD Radeon RX 9070（15.8 GB VRAM，RDNA4）** | WSL2 `PyTorch 2.9.1+rocm7.2.1`，**`bf16=True`** 已验证可用 |
| **内存** | **32 GB（31.2 GB 可用）** | WSL2 当前默认分配 `15 GiB`（后续若需要可通过 `%USERPROFILE%\.wslconfig` 放宽至 `24GB`） |
| **已有编译工具** | WSL2 已有 `/usr/bin/gcc` | **`rustc` / `cargo` / `maturin` 尚未安装**（Phase 0 第一步安装） |

**本地端到端实测参考（2026-12-05，当前 Python 引擎 + 5.70M 网络）**：
- `async 16w×32g×64 (32,768 batch, mb=8)` 稳态 **`~6,800–7,800 dec/s`**（已快于 Colab L4，RSS `2.81 GB`，VRAM `8.28 / 15.8 GB`）；
- 耗时剖面：`time_env = 0.08s | time_act = 4.4s | time_learn = 4.6s` —— **7950X CPU 闲置 80%+，主要开销在 WSL2 ROCm 小 batch kernel launch**。
- **对 Rust Gumbel AlphaZero 的直接指导**：Rust 侧用 16 核多线程并行维护大量异步搜索树，攒足 **大 batch 叶子节点（如 `B = 256–1024`）** 统一交给 RX 9070 做 `bf16` 批量前向，既彻底吃满 7950X，又完全规避 ROCm 小 batch 调度损耗！

---

## 3. 目录位置、运行环境与关键资产清单

### 3.1 路径约定（严禁混淆）
- **当前 IDE 工作区**：`f:\ark nova ai`（前端 3D 展示 + 本交接文档所在位置，**不是训练源码库**）
- **训练工作根目录**：
  - Windows：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training`
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training`
- **Python 权威真值引擎 & 归档 PPO 仓库（冻结只读作为 Oracle，勿破坏）**：
  - Windows：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\python-marine-draft-20261114`
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114`
- **建议新建的 Rust 路线 B 独立仓库目录**：
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/arknova-rs`
  - （注：编译 `target/` 建议放在 WSL2 原生 ext4 文件系统如 `/root/cargo-target/arknova-rs`，通过 `CARGO_TARGET_DIR` 指定，避免 NTFS `/mnt/f` 跨盘 I/O 拖慢 Rust 增量编译！）
- **磁盘上已有的早期 Go 参考引擎（仅供参考，勿作为真值源）**：
  - `<训练根目录>\research\native-ppo-mixed75-league-v1-20261031\engine-source`（注意：**一切规则以 `python-marine-draft-20261114` 为唯一真值源**，因后者包含全部 P0/P1 修复、Marine Worlds、Draft、Promo 及精确 `endgame.py`）。

### 3.2 Python 环境与启动前必备
- **WSL2 ROCm GPU 主环境**：
  ```bash
  source /mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/ppo-v1/rocm-env.sh
  export ARKNOVA_FASTFORWARD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  /root/arknova-ppo/venv/bin/python ...
  ```
- **Windows PyTorch CPU 环境**：`F:\OpenAI\Documents\Codex\.venvs\arkppo\Scripts\python.exe`（无 `pytest`，单测用 `python tests/<file>.py -v` 或 `python tools/run_upstream_tests.py --skip-slow`）。

### 3.3 硬性红线
1. **严禁触碰端口 `8787` 与 `18793`**（`18793` 为外部在线推理服务）。
2. **未经用户明确指令，禁止执行任何 Google Drive 写操作（`gdrive mutate`）**。
3. **禁止绕过任何网站认证、反爬或平台服务条款**。

### 3.4 现存基准冠军与验收对手（均已核实存在）
所有新 Rust + Gumbel AlphaZero 模型必须与以下现役冠军做对称换边头对头验收：
- **现役最强 `map0` 冠军（`u=7000`, B2）**：
  `<Python仓库>\experiments\cloud_phase0_v17_20261203\ema_286M.pt`（可跑 `PolicyBot` 与 `EndgameOnlyPolicyBot` 两档！）
- **PPO 暂停前完整归档包**：
  `<Python仓库>\experiments\cloud_phase0_v17_20261203\arknova_phase0_v17_cloud_20261203.zip`（含已封装的 `EndgameOnlyPolicyBot`、cgroup 25 核修复、True Combo #3）
- **其他本地对照权重**：
  - `C:\Users\Administrator\Downloads\model_405M.pt`（5090 新训对照，略弱于 `ema_286M.pt`）
  - `<Python仓库>\experiments\py-20m-mix25-u24k-cont-fp32-20261125\ema_289M.pt`（旧 25 图 20M 基线）
- **Google Drive 备份 ID（只读参考）**：
  - `map0_b2_hbuild` 目录：`1vFSjb2K0FOQ2ItUrQ1qnVw-wyr4ftats`（含 `ema_286M.pt`: `1Hl9djix7-WkF49cgR3jEPO-VPVboj6LA`，`model.pt`: `1nLoIUaxOaI56X_P6uVie7YhdJqBGZpXZ`）

---

## 4. Python 权威规则引擎资产盘点（待移植规模清晰可控）

整个 `arknova/` 核心规则引擎（不含 `bot.py` 507 行）仅 **21 个文件、6,842 行纯 Python**，且卡牌/地图数据全部外置为 JSON，**非常适合系统化逐层移植到 Rust**：

### 4.1 规则核心模块清单（`arknova/`，共 6,842 行）
| 层级 | 文件 | 行数 | 职责说明 |
| :--- | :--- | ---: | :--- |
| **L0 数据与常量** | `tables.py` / `cards.py` / `promo.py` / `mapinfo.py` | 471 | 数值表、卡牌加载、Promo 包、地图元信息 |
| **L1 棋盘与布局** | `hexmap.py` / `maps.py` / `map_rules.py` | 1,139 | 六边形拓扑、多格建筑枚举与连通性（**最大性能热点，Rust 用 `u64` 位图加速！**）、25 张地图特殊格规则 |
| **L2 核心状态与主循环** | `state.py` / `engine.py` / `draft.py` / `final_scoring.py` / `marine_scoring.py` | 1,639 | 决策栈 `Frame`、5 张行动卡、休息结算、起手/海扩轮抽、终局与海扩计分 |
| **L3 动物与通用效果** | `abilities.py` / `abilities_basic.py` / `abilities_action.py` / `effects.py` | 1,733 | 动物能力、释放/猎捕/抓取/催眠等全部效果 |
| **L4 赞助商与海扩专有** | `sponsor_rules.py` / `sponsor_effects.py` / `marine.py` / `marine_sponsors.py` | 1,858 | 赞助商条件与效果、海洋生物/礁岩/波浪/新大学/新行动卡 |

### 4.2 静态数据与现有测试资产（直接复用！）
- **静态 JSON 数据（`data/`）**：`cards.json`、`cards_base.json`、`marine-maps.json`、`marine-opening.json`、`overrides.json`、`peaceful-alternatives.json`、`journal-card-names.json` —— **Rust 引擎直接解析同一套 JSON，严禁手工重写 300+ 张牌数值！**
- **755 项现有规则测试**：`python tools/run_upstream_tests.py --skip-slow`（已验证 `755 passed, 18 skipped, 0 failed`）+ `tests/test_true_combo3.py` & `tests/test_rl_phase0.py`（WSL2 `25/25 OK`）。
- **逐手一致性（Parity）验证框架参考**：`tools/check_game_parity.py` 与 `tools/run_parity_matrix.py`（可复刻其“同种子 + 逐手比对合法 `option.key` 集合与关键状态快照”方法论，打造 Rust vs Python 的 100% Parity 校验器）。
- **特征编码 / 网络 / 终局求解参考**：`arknova/rl/encode.py`（1,258 行）、`_encode_cy.pyx`（590 行）、`model.py`（688 行）、`endgame.py`（299 行）、`play.py`（557 行，含零泄漏 determinization 逻辑）。

---

## 5. 必须继承的工程铁律与技术红线

### 5.1 六条工程铁律
1. **严禁盲目堆开关**：每次算法/架构改动必须做**单变量消融**，禁用历史上已被淘汰的黑名单机制（如 `speed_bonus`、`big_build_floor`、破坏策略无偏性的硬性奖励塑形等；完整审计见旧对话 artifact `combo_forensic_audit.md`）。
2. **Amdahl + 同机实测**：任何性能优化先量热点，再在同硬件做 BEFORE/AFTER 对比。
3. **严格统计验收**：模型强弱评测一律使用 **对称换边发牌、`N >= 100` 局**，报告胜率、配对平均分差、标准误、95% CI 与 p-value。
4. **缓存/克隆/零泄漏强制单测**：任何状态拷贝、增量缓存、位图加速、特征编码、树搜索确定化，必须配套严格单元测试。
5. **只信真实 LIVE 指标**：不信代理自嗨指标；定期与固定锚点（`ema_286M.pt`）真实对抗验证。
6. **严禁脑补未测数值**：所有速度、显存、胜率数字必须来自实际运行输出。

### 5.2 Ark Nova 树搜索专有红线（P0 级）
1. **严格零信息泄漏（Zero-Leak Determinization）**：
   - Ark Nova 含不可见信息（牌堆顺序、对手暗牌、对手终局计分卡）。
   - 搜索树根节点**绝对禁止**直接 clone 含真实牌堆的 `GameState` 进行前瞻！必须先按当前决策玩家公开视角，将所有未公开牌（牌堆 + 对手未知手牌 + 对手未知终局卡）**重新洗牌确定化（Determinization）**，或采用多世界根采样（Multi-World Root Determinization / IS-Gumbel）。
2. **极速 `Clone` 数据结构设计**：
   - Rust `GameState` 必须围绕 **值语义、固定长度数组、`u64`/`u128` bitset、扁平 `SmallVec` / 紧凑枚举** 设计，避免 `HashMap<String, ...>` 和堆上分散小对象；目标单次 `state.clone()` **`< 1–3 μs`**，且全盘零字符串比较（所有卡牌/地图/动作在加载期映射为紧凑 `u16` ID）。
3. **决策栈（`state.stack`）与宏回合（Macro-Turn）设计**：
   - Ark Nova 存在“主行动 + 连锁子决策弹窗栈”（如打动物触发放置奖励、抓拍、弃牌、选合作动物园等）。
   - **务实演进顺序**：Phase 1–2 先保持与 Python **1:1 同粒度的决策节点**（确保 100.00% 逐手 Parity 零歧义）；Phase 3 搜索时，单合法选项节点由 Rust 引擎自动快进（已有逻辑），子节点分支可无缝纳入同一棵搜索树（或对同玩家连续子决策不翻转价值符号，只在实际换人时取负号——**务必写单测验正负号切换！**）。

---

## 6. 路线 B 分阶段实施蓝图（Phase 0 → Phase 4）

### Phase 0：Rust 工具链搭建 & Parity 契约设计（预计 1–2 天）
- [ ] 在 WSL2 安装 Rust stable（`rustup`）与 `maturin`（对接 `/root/arknova-ppo/venv` 的 Python 3.12）。
- [ ] 在 `<训练根目录>/research/arknova-rs` 初始化 Cargo Workspace（`arknova-core` 纯引擎库 + `arknova-mcts` 搜索与批量队列 + `arknova-py` PyO3 绑定），并将 `CARGO_TARGET_DIR=/root/cargo-target/arknova-rs` 写入环境脚本避免 NTFS 编译卡顿。
- [ ] 设计 **Rust ↔ Python 逐手 Parity 校验器**（参照 `tools/check_game_parity.py`）：给定同一初始发牌（直接从 Python 导出的初始状态 JSON，绕开 RNG 实现差异！），每一步比对：
  1. 合法 `Option` canonical key 集合 100% 相等；
  2. 执行同一动作后，双方 `appeal / conservation / money / reputation / xtokens / break_pos / hand / zoo / enclosures / slots / stack / over / final_vp` 100% 相等。

### Phase 1：Rust 核心规则引擎分层移植（先 `map0`，后全 25 图）
按依赖自底向上分 4 个子里程碑，**每完成一层立刻补单测 + Parity**：
- **M1.1 数据与六边形位图内核**：直接加载 `python-marine-draft-20261114/data/*.json`；用 `u64` 位图实现 `hexmap` 邻接、水源/岩石检测、已占地/空地、所有形状多格建筑放置合法枚举。
- **M1.2 状态机骨架与基础主循环**：`GameState`、5 张行动卡（含海扩非对称行动卡）、休息条与休息结算、终局触发、`final_scoring` + `marine_scoring`。
- **M1.3 轮抽 + 动物/基础能力/效果**：`draft`、`abilities_basic`、`abilities_action`、`effects`。
- **M1.4 赞助商 + 海扩专有 + Promo + 25 图特殊格**：`sponsor_rules`、`sponsor_effects`、`marine`、`marine_sponsors`、`promo`、`map_rules`。
- **Phase 1 验收 Gate（全部通过才能进 Phase 2）**：
  1. `map0`（先）及全部 25 图（后）随机与策略驱动 **≥ 1,000 局完整逐手 Parity 100.00% 零差异**；
  2. 性能达标：单核纯模拟 **`≥ 150,000 dec/s`**（相对 Python `5,678 dec/s` 提速 **≥ 30×**），`state.clone()` **`< 3 μs`**。

### Phase 2：Rust 编码器 + 批量搜索器 + 挂载现役 `ema_286M.pt` 验证
- [ ] 在 Rust 中实现与 `arknova/rl/encode.py` 完全一致的特征编码（直接零拷贝写入预分配共享 buffer / NumPy array，写逐元素 `max_abs_diff == 0` 单测）。
- [ ] 在 Rust 中实现 **零泄漏 `EndgameOnly` 精确终局求解器** 与 **并发多线程 Root-Determinized Gumbel MCTS 搜索器**（带虚拟损失 / 叶子集中攒 batch 送 RX 9070 推理）。
- [ ] **Phase 2 验收 Gate（不用重新训练就能先收割一波实证！）**：
  - 挂载现役 `ema_286M.pt`，实测 **Rust Gumbel 搜索 + RX 9070 大 batch 吞吐（sims/s 与 games/h）**；
  - 实测 **Rust-EndgameOnly** 速度（预期从 Python `22.8s/局` 压到 `< 1s/局`！）及与 Python 版 `EndgameOnly` 结果一致性；
  - 跑 `N >= 100` 对称评测：检验 Rust Gumbel 搜索 + `ema_286M.pt` 对纯 `ema_286M.pt` 的真实胜率。

### Phase 3：Gumbel AlphaZero + HL-Gauss + KataGo 辅助目标训练闭环（本地 7950X + RX 9070）
- [ ] **网络头升级**（复用现有已验证的 Hex-GNN + Set-Attention + 层次动作主干，升级输出头）：
  - **价值头**：改为 **ICML 2024 HL-Gauss 分类分布式价值头**（如 51 bins 预测终局分差/胜率分布，彻底替代标量 MSE）；
  - **KataGo 稠密辅助头**：同时预测双方最终 VP、VP 分差、剩余回合数、行动卡升级掩码、保护项目归属等（仅训练期附加辅助 loss，推理期零开销）。
- [ ] **训练算法（高样本效率组合）**：
  - **Gumbel AlphaZero（ICLR 2022）**：低模拟预算（**16–32 sims/步**）下通过 Gumbel-Top-k + Sequential Halving 保证策略改进目标无偏单调；
  - **Playout Cap Randomization（KataGo）**：约 25% 决策做满预算搜索（如 32 sims，写入策略训练目标），约 75% 决策做极轻搜索（如 4–8 sims，仅推进对局产生价值样本），本地提速 ~3×；
  - **Replay Buffer + 异步 Rust 自博弈池**：16 核 Rust 自博弈线程持续填充环形缓冲区，RX 9070 异步从缓冲区大 batch 采样训练（并每隔 N 步热更新自博弈推理权重）。
- [ ] **Phase 3 验收 Gate（`map0` 2p Marine + Draft + Promo）**：
  1. `v_corr`（中盘价值相关性）突破前期 PPO 天花板 `0.54`，迈向 **`0.65–0.75+`**；
  2. `N >= 100` 对称发牌对阵 **`ema_286M.pt`（Greedy 与 `EndgameOnly`）**：先稳定超过 **`55%`（`p < 0.05`）**，进而冲击 **`70%–80%+`**；
  3. 行为审计打破「8 亭子 / 0 五格建筑 / 0 赞助 II」锁定。

### Phase 4：全 25 图泛化与推理期多世界搜索（冲击 BGA 500+ Elo）
- [ ] 将已验证的 `map0` Gumbel AlphaZero 配方扩展至全 25 图（含地图均衡采样与跨图 Elo 追踪）。
- [ ] 推理期结合 **多世界 Root Determinization（如 4–8 个确定化世界并行 Gumbel 汇总）+ Rust 精确终局求解器**，实现本地秒级强力落子（也可对接线上推理服务）。

---

## 7. 新对话开局建议（可直接复制发送）

> 请先阅读 `f:\ark nova ai\RUST_GUMBEL_AZ_HANDOFF.md`。我们现在正式启动 **路线 B（Rust 核心引擎 + Gumbel AlphaZero）**，请严格遵守文档中的目录规范、端口红线和六条工程铁律。先从 **Phase 0** 开始：检查/安装 WSL2 Rust 工具链（`rustup` + `maturin`），并结合 `python-marine-draft-20261114` 的 `data/` 与 `arknova/` 结构，给出 `arknova-rs` 的 Workspace 架构设计与 Rust↔Python 逐手 Parity 契约，确认后开始 M1.1 编码。
