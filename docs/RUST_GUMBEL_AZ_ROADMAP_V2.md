# Ark Nova 路线 B 修订实施路线图 V2（Rust 核心引擎 + 分层宏感知 Gumbel AlphaZero）

> 文档版本：V2.0（红队审计修订版，2026-12-05）  
> 前置参考：[RUST_GUMBEL_AZ_HANDOFF.md](file:///f:/ark%20nova%20ai/RUST_GUMBEL_AZ_HANDOFF.md)  
> 战略目标：**在严格锁定垂直切片（`2p + Marine Worlds + Draft + Promo + map0`）内，用 Rust 构建与 Python 权威引擎 100.00% 逐手同构的高速内核、完整零泄漏确定化与分层宏感知 Gumbel AlphaZero 训练闭环，在本地 7950X + RX 9070 上零人类牌谱稳定击败现役最强 PPO 冠军 `ema_286M.pt`（Greedy 与 EndgameOnly 两档）并打破局部最优锁定；闭环验证成功后再扩展至全 25 图。**

---

## 0. 硬性红线、六条铁律与冻结 Oracle 基准

### 0.1 硬性红线（永久生效）
1. **严禁触碰端口 `8787` 与 `18793`**（`18793` 为外部在线推理服务）。
2. **未经用户明确指令，禁止任何 Google Drive 写操作（`gdrive mutate`）**。
3. **禁止绕过任何网站认证、反爬或平台服务条款**。
4. **Python 权威引擎目录绝对只读**：严禁修改 `python-marine-draft-20261114` 内任何规则或数据文件。

### 0.2 六条工程铁律
1. **严格单变量消融**：每次算法、特征或搜索机制改动必须单变量对照，严禁打包改 3–5 个开关（吸取 `model_405M.pt` 同时关 `pool_fraction` + 3× 加速杀熵 + 换计算栈导致归因污染的教训）；禁用已被淘汰的黑名单塑形开关（`speed_bonus`、`big_build_floor` 等）。
2. **Amdahl 定律 + 同机实测**：先量瓶颈再优化，避免为非瓶颈指标做过度设计。
3. **严格统计验收**：模型强弱评测一律使用**对称换边发牌、`N >= 100` 局**，报告胜率、配对平均分差、标准误、95% CI 与 p-value。
4. **克隆 / 缓存 / 确定化 / 符号翻转强制单测**：任何加速结构、特征编码、隐藏信息屏蔽与搜索树回传必须配套独立单测。
5. **只信真实 LIVE 指标，淘汰假代理 Gate**：以对固定锚点 `ema_286M.pt` 的真实对称对抗胜率与分回合段校准误差（Brier / ECE / 分差 MAE）为准，**废除全盘 `v_corr -> 0.65–0.75+` 作为硬 Gate**。
6. **严禁脑补未测数值**：所有速度、显存、内存与胜率必须来自真实运行输出。

### 0.3 冻结 Oracle 版本指纹（防漂移锁定）
- **权威路径**：
  - Windows：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\python-marine-draft-20261114`
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114`
- **38 个核心源码与数据文件联合 SHA256**（覆盖 `arknova/*.py`、`arknova/actions/*.py`、`arknova/rl/encode.py`、`arknova/rl/endgame.py`、`data/*.json`）：
  ```text
  1e41ae3b63368d850c9d34a9a536260085b4a05280ac497a9c1005b675731a5a
  ```
- **现役对照锚点**：
  - `ema_286M.pt`（v17, `u=7000`, `286.7M`, `privileged_value=True`, B2 `build_entropy_intra_scale=0.15`）：`<Python仓库>/experiments/cloud_phase0_v17_20261203/ema_286M.pt`（支持 `PolicyBot` 与 `EndgameOnlyPolicyBot` 两档）。

---

## 1. 垂直切片（Slice 1）精确范围与资产盘点

### 1.1 明确锁定范围（Slice 1：Phase 0 → Phase 3）
| 维度 | Slice 1 锁定值 | 延期至 Phase 4（架构预留扩展位） |
| :--- | :--- | :--- |
| 玩家数 | **2 人（`n_players = 2`）** | 3–4 人 |
| 规则集 | **Marine Worlds（`marine_preview = True`, `peaceful = False`）** | 基础版 `base` 规则、和平模式 `peaceful = True` |
| 开局机制 | **非对称行动卡轮抽（`marine_draft = True`）+ 8 留 4 起手** | 标准固定 5 行动卡开局 |
| Promo 包 | **全部启用（`arcade` `#281` + `dice-tower-2024` `#282, #561`）** | 单独开关组合 |
| 地图 | **`map0`（58 格，无地图特异能力、无预建建筑）** | 其余 24 张图及其 `map_rules`（商业港/观察塔/户外区/大洲区/区域收入等） |

> **关键边界说明**：即使锁定 `map0`，因启用 Marine Worlds 与 Promo `#281`（Arcade），休息阶段仍会触发 `map_rules.py` 中的**收入排序帧**（`token` + `break_income_entry`，对应 `push_arcade_break_order` 与 `push_marine_break_order_if_needed`），因此该机制**纳入 Slice 1**；其余 24 张图专有帧（`map_continent_*`、`map_rescue_*`、`map_region_income`、`map_store_card`、`sell`、商业港/存储卡 `EXTRA_OPTIONS`）**全部排除出 Slice 1**。

### 1.2 真实代码与数据规模校正（修正 V1 漏算）
经实查完整源码树，Python 规则内核并非 V1 所称 6,842 行，而是含 `arknova/actions/`（1,698 行）在内的 **28 文件 / 8,540 行**（外加 `encode.py` 1,258 行、`endgame.py` 299 行）：

- **卡牌与地图数据源**（Rust 直接解析同一套 JSON，不手工抄牌面）：
  - `data/marine-opening.json`：296 张 Marine 卡牌（160 动物、80 赞助商、39 保护项目 [13 base / 10 release / 6 management / 5 breed / 5 normal]、17 终局计分卡）。
  - `data/cards.json`：仅读取 Promo `#281`（Arcade）、`#282`（Promotion Team）基础元数据，以及为 v17 编码器 100% 对齐 `CARD_IDS`（`N_CARDS = 300`）与 `card_features()` 所需字段；Promo `#561`（Capybara）按 `cards.py:55-61` 构造。
  - `data/marine-maps.json`：Slice 1 仅运行 `map0`（58 格，6 种覆盖奖励：`clever_1 / money_10 / money_5 / reputation_2 / take_card_1 / x_1`，7 个左侧奖励标记、4 个合作动物园槽、3 个大学槽）；编码器保留 `board_table` 全表接口以兼容 v17 权重。
- **状态机规模（全量 vs Slice 1 有效集合）**：
  - Python 全量共 **75 `CHOICES` + 32 `AUTOS` + 5 `ACTIONS` = 112 处理器**；
  - 剔除 `base`-only 与非 `map0` 地图专有帧后，Slice 1 有效处理器约 **~64 `CHOICES` + ~27 `AUTOS` + 5 `ACTIONS`**，且只需处理 1 个全局 `EXTRA_OPTIONS/EXTRA_APPLY`（`_held_track_options` / `use_track_tile`）。
- **硬编码特殊卡逻辑（共 92 个卡 ID，需系统化归类移植，绝非纯数据驱动）**：
  - 动物基础/动作/海扩能力（`abilities_basic` / `abilities_action` / `marine`：猎捕、拾荒、掘地、抓拍、育儿袋、抗性、催眠、盗窃、毒液、缠绕、滑翔、锯木、潜水、鲨鱼袭击、礁岩、波浪等）；
  - 80 张赞助商条件与效果（`sponsor_rules` / `sponsor_effects` / `marine_sponsors`，含 `#219` 无视地形、`#227` WAZA、`#253` Okapi、`#269` 扩建、`#270` 探险、`#274` 终局魅力比较、`#279` 水下隧道、`#280` 搬迁最多 3 栋建筑等）；
  - 3 张 Promo 卡（`#281` 休息排序与终局魅力比较、`#282` 搜寻人物赞助商与人物触发、`#561` 水豚特例不合并收集）；
  - 两大高复杂度机制（需重点设计干净数据结构）：
    1. **海扩效果收集重排器**（`_marine_collector` + `marine_reef_order` + `marine_project_reward_order`）；
    2. **海扩毒液支付前瞻过滤**（`_filter_marine_venom`，在未清除己方毒液且现金边界不足时，探测合法分支是否会陷入无法支付毒液费用的死胡同）。

---

## 2. 硬件约束、实测吞吐基线与基础设施决策

### 2.1 本机已实测基线（2026-12-05）
- **CPU**：AMD Ryzen 9 7950X（16 物理大核 / 32 线程）
- **GPU**：AMD Radeon RX 9070（15.8 GB VRAM, WSL2 `PyTorch 2.9.1+rocm7.2.1`, `bf16=True`）
- **实测 RX 9070 `bf16` 推理吞吐（`ema_286M.pt`，平均 15.1 options/decision）**：
  - `B = 64`：`4.61 ms` → `13,881 evals/s`
  - `B = 128`：`4.87 ms` → `26,292 evals/s`
  - `B = 256`：`5.66 ms` → `45,246 evals/s`
  - `B = 512`：`7.83 ms` → `65,353 evals/s`
  - `B = 1024`：`12.74 ms` → **`80,386 evals/s`**
- **实测 `ema_286M.pt` 在 `map0` 的真实决策树统计**：
  - 每局非强制决策数均值 **`359.4`**，双方总回合 `69.6` → **每回合平均 `5.16` 个微决策**；
  - 全局合法选项均值 `12.1`，`turn` 均值 `12.0`（max `30`），**`act_build` 均值 `50.7`（P90 = `101`, max = `192`）**。

### 2.2 关键基础设施决策（已拍板）
1. **源码与构建根目录放 WSL2 原生 ext4**：
   - 主工作目录：**`/root/arknova-rs`**（独立 Git 仓库，根配 `.gitattributes` 强制 LF），编译缓存 `CARGO_TARGET_DIR=/root/cargo-target/arknova-rs`。彻底规避 `/mnt/f` NTFS 9P 协议拖慢 `cargo` / `git` 与 CRLF 换行坑。
   - **归档同步目录**：每个里程碑 Gate 通过后通过 `git bundle` / `rsync` 镜像备份至 `/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/arknova-rs`（Windows 可见持久化备份）。
2. **WSL2 内存放宽**：
   - 将 `C:\Users\Administrator\.wslconfig` 从 `memory=16GB, swap=4GB` 调整为 **`memory=22GB, swap=6GB`**（为 Windows 宿主保留 ~9 GB，为 Phase 3 并发搜索树 + Replay Buffer 留足安全余量；可在启动 Phase 3 前安排一次 `wsl --shutdown` 生效）。
3. **WSL2 网络与镜像源**：
   - 针对 WSL2 NAT 模式 `localhost` 代理不可用警告，Phase 0 先测直连 `sh.rustup.rs` 与 `crates.io`；若受限则显式配置国内镜像（`RUSTUP_DIST_SERVER` / `RUSTUP_UPDATE_ROOT` / Cargo sparse 源）完成零卡顿安装。
4. **Amdahl 定律校正性能门槛**：
   - 扣除 H2D 传输与同卡 Learner 反向传播后，RX 9070 净自博弈推理上限约 `30k–45k evals/s`，分摊到 16 物理核仅需 `2k–3k sims/s/核`。
   - 因此 Phase 1 务实性能 Gate 定为：**单核纯模拟 `≥ 50,000 dec/s`、`state.clone() < 5 μs`**（已超 GPU 供给能力一个量级）。优先保证代码可读性、类型安全与 100% Parity，禁止过早 `unsafe` 微优化。
5. **单 GPU 独占调度（规避 ROCm 多 Stream 稳定性坑）**：
   - 保持 `model.py` 已验证的 RDNA4/ROCm 规避补丁（强制 Math SDPA、CPU 侧预计算 `owner`）；
   - Phase 3 采用 **Rust 16 核多线程异步搜索 + Python 单 GPU 线程时间片轮转（批量推理 ↔ 批量训练）**，杜绝多进程/多 CUDA stream 抢占 RX 9070 引发的死锁或性能回退。

---

## 3. `arknova-rs` Workspace 架构设计

```text
/root/arknova-rs/
├── Cargo.toml                      # Workspace root (edition = 2021, release: opt-level=3, lto="thin")
├── .gitattributes                  # * text=auto eol=lf
├── crates/
│   ├── arknova-core/               # 纯 Rust 规则内核（零 PyO3/PyTorch 依赖）
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── data/               # 静态只读表：加载 marine-opening.json / marine-maps.json / promo
│   │       ├── rng.rs              # GameRng: SmallRng (生产) + PyMt19937 (100% CPython 兼容，Parity 用)
│   │       ├── hex.rs              # 58 格 u64 位图棋盘、形状预计算表、合法落点枚举、增量掩码
│   │       ├── ids.rs              # 紧凑 Copy ID：CardId(u16), CellId(u8), BldgId(u8), ActionKind(u8)
│   │       ├── state.rs            # 值语义 GameState, Player[2], Zoo, Frame(enum), ActionKey(enum)
│   │       ├── engine.rs           # new_game / legal_options / step / _settle / _filter_marine_venom
│   │       ├── draft.rs            # Marine 行动卡轮抽状态机
│   │       ├── actions/            # animals.rs / association.rs / build.rs / cards.rs / sponsors.rs / relocate.rs
│   │       ├── effects.rs          # 通用增益/抽弃牌/展示区波浪补充/保护项目/_marine_collector
│   │       ├── abilities.rs        # 基础动物能力 + 动作类能力（催眠/盗窃/毒液/缠绕）
│   │       ├── sponsors.rs         # 赞助商条件/被动/即时/收入/终局（含 marine_sponsors 80 卡与 #280 搬迁）
│   │       ├── marine.rs           # 水族馆分配、礁岩触发、标记、掘地、鲨鱼、滑翔、锯木、搜索牌堆等
│   │       ├── promo.rs            # Promo #281 / #282 / #561 与 break 收入排序帧 (token/break_income_entry)
│   │       ├── scoring.rs          # final_scoring + marine_scoring + 无副作用 projected_final_vps
│   │       └── determinize.rs      # 完整 6 隐藏区零泄漏确定化（含开局 draft/display 与 final_discard/pouches）
│   ├── arknova-encode/             # 纯 Rust 特征编码器（直接写入扁平切片，零拷贝给 PyO3）
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── v17.rs              # 与 Python encode.py v17 逐元素 bit-exact 对齐（Phase 2 挂载 ema_286M）
│   │       ├── v18.rs              # Phase 3 升级版：去特权主观测 + 补齐 housing（动物↔笼子映射）特征
│   │       └── compact.rs          # Replay Buffer 紧凑序列化（<1.2 KB/样本）与多线程实时批量解码
│   ├── arknova-search/             # 纯 Rust 并发搜索与自博弈池
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── endgame.rs          # 零泄漏精确终局求解器（宏回合 beam + projected_final_vps + CRN）
│   │       ├── gumbel.rs           # 分层预算 + 13 类建造分桶 + 树内子决策快进 Gumbel MCTS
│   │       ├── batch_pool.rs       # 16 核多线程 512–1024 并发树队列 + 虚拟损失 + 攒大 Batch 推理
│   │       └── replay.rs           # 环形紧凑 Replay Buffer（支持 Playout Cap 全搜/轻搜样本标记）
│   └── arknova-py/                 # maturin + PyO3 薄绑定层（对接 /root/arknova-ppo/venv Python 3.12）
│       └── src/lib.rs              # 暴露 ParityEnv / RustEndgameBot / RustGumbelBot / SelfPlayPool
├── python/
│   ├── parity/                     # Rust ↔ Python 逐手 Parity 校验器与回归脚本
│   └── train_gumbel_az.py          # Phase 3 Gumbel AlphaZero + HL-Gauss + KataGo 辅助头训练主循环
└── scripts/
    ├── env.sh                      # CARGO_TARGET_DIR + ROCm 环境统一入口
    └── check_oracle_sha.py         # 启动前校验 Python Oracle 38 文件联合 SHA256
```

### 3.1 核心数据结构原则（防堆碎片、保极速 `Clone`）
- **零字符串热路径**：卡牌 ID 在加载期按 `encode.py` 顺序映射为 `CardId(u16)`（`0 = None`，`1..=299`），所有判断（如是否 `#219` / `#280` / `#281`）全用 `const CARD_219: CardId = ...` 整数比较；仅在 Parity 导出 / 调试日志时反查字符串表。
- **紧凑值语义状态**：
  - `Zoo`: 4 个 `u64` 位图（`occ_mask`, `adj_mask`, `kiosk_ban_mask`, `tunnel_water_mask`）+ `[u8; 58]` `cell_owner`（`0xFF` 为空）+ `SmallVec<[Building; 24]>`；每个 `Building` 用 `cells: u64` 替代 `frozenset`。
  - `Player`: 固定 2 席 `[Player; 2]`；手牌、动物园牌、终局牌、合作动物园、大学、标记、行动卡槽全部采用 `SmallVec` / 固定数组 / `u16`/`u32` bitset（如 `upgraded: u8`, `claimed_track_tiles: u16`, `used_track_tiles: u16`）。
  - `Frame` & `ActionKey`：全部定义为强类型 `enum`（杜绝 `HashMap<String, Value>`），单次 `GameState::clone()` 仅为数 KB 连续内存拷贝，自然达到 `2–4 μs`。

---

## 4. 三大核心技术契约（修正红队全部缺陷）

### 4.1 契约一：Rust ↔ Python 全盘逐手 Parity 契约（含局中 RNG）
1. **Oracle 指纹校验**：每次运行 Parity 校验器前自动核验 Python Oracle 38 文件联合 SHA256，不匹配直接报错中止。
2. **CPython 兼容 `PyMt19937`**：
   - 在 `arknova-core/src/rng.rs` 实现 ~50 行标准 MT19937（完全复刻 CPython `random.Random` 的 `seed(int)`、`getrandbits`、`randbelow`、`shuffle`、`choice`、`randrange`）。
   - **收益**：不仅开局发牌完全一致，连局中全部 9 处 `state.rng` 调用（牌堆重洗、终局牌重洗、盗窃 `randrange`、拾荒洗弃牌堆、轮抽第 3 轮同色补牌 `choice`）也实现**全盘 100% 比特级同步**，彻底消除假分叉；同时保留「任意状态 JSON 快照导入」接口，支持精准定向复现单卡边界用例。
3. **逐手双重断言**：
   - **合法动作集合**：将 Rust `ActionKey` 与 Python `Option.key` 同时序列化为规范 JSON/tuple key（例如 `["build","enclosure",3,[[0,0],[0,1],[1,0]]]`），断言 **`set(rust_keys) == set(py_keys)` 且两边均无重复项**；
   - **全字段状态快照**：执行相同 canonical key 后，断言以下全部字段 100% 相等：
     - 全局：`over`, `scores`, `current`, `break_pos`, `break_by`, `end_by`, `final_turns`, `final_card_discarded`, `donations`, `deck`（完整序列）, `discard`（完整序列）, `display`, `display_marks`, `final_deck`, `final_discard`, `base_projects`, `projects`, `project_tokens`, `partner_zoos_available`, `universities_available`, `animal_university_taken`, `bonus_tiles`, `action_draft`, `stack`（深度 + 顶帧 `kind/player`）。
     - 每席玩家：`appeal`, `conservation`, `money`, `reputation`, `xtokens`, `workers`, `workers_out`, `slots`, `upgraded`, `action_variants`, `action_tokens`, `hand`, `public_hand`, `zoo_cards`, `final_cards`, `housing`, `aquarium_animals`, `marine_pouches`, `tucked`, `tokens`, `partner_zoos`, `universities`, `support_history`, `donations`, `claimed_track_tiles`, `used_track_tiles`, `card_tokens`, `buildings`（`kind/size/cells/occupied/used/name`）, `turns_taken`。
4. **退出 Gate**：
   - 从 Python 现有测试集抽取的 Marine + Promo + `map0` 专项场景测试 **100% 通过**；
   - **500 局随机策略 + 500 局 `ema_286M.pt` 策略驱动（共 1,000 局完整对局，约 35–60 万决策步）100.00% 零差异**。

### 4.2 契约二：完整 6 隐藏区零泄漏 Determinization 契约
在 `arknova-core/src/determinize.rs` 中，任何面向 `actor` 的确定化采样 `determinize(state, actor, rng)` **必须一次性重洗全部 6 类不可见区域**（补齐 Python `play.py` 漏掉的 4 处）：
1. **主牌堆 `deck`**；
2. **对手未知 `hand`（排除公开见过的 `public_hand`）与 `stored_cards`**；
3. **对手面朝下塞入的 `tucked` 与 `marine_pouches`**（与上述 1、2 合并入主暗牌池统一排序再洗牌回填）；
4. **开局期未公开的展示区 `display`**：当处于 `action_draft` 或 `setup_keep` 帧时，`display` 规则上尚未翻开，必须一并归入主暗牌池重洗后再重新抽出 6 张（含波浪规则）；
5. **终局牌堆 `final_deck` + 对手 `final_cards` + 对手暗弃的 `final_discard`**（合并入终局暗牌池排序后统一重洗回填）；
6. **开局轮抽隐藏区 `action_draft`**：当 `state.action_draft` 存在时，仅保留 `actor` 已知的己方 `packet / kept / required` 及历史已传过的公开牌信息，将对手未知的 `packet / kept / pool / final` 合并重洗（满足同色合法约束）。

> **强制零泄漏单测**：分别在 `action_draft`、`setup_keep`、中盘带 `final_discard` + `marine_pouches`、终局 4 个阶段，篡改全部对手暗牌/牌堆/隐藏展示区，断言 Rust 搜索器输出 **bit-identical**！

### 4.3 契约三：解决「5.16 步/回合 × 32 sims」矛盾的分层宏感知 Gumbel MCTS 契约
为解决微决策粒度下浅预算搜索「看不穿 1 个回合」且「50 个亭子落点挤爆 5 格建筑」的致命缺陷，搜索层采用三项正交设计：
1. **节点预算分级 + Playout Cap Randomization**：
   - **战略主节点**（`turn`、`upgrade`、`upgrade_or_worker`、`setup_keep`、`action_draft`）：在 Full Search（占 30% 决策）分配 **`64 sims`**（后续可单变量消融测试 96/128）；在 Fast Search（占 70% 决策）分配 **`8–12 sims`**（仅用于推进局势与生成价值样本，不写入策略目标）。
   - **执行型子决策节点**（如简单弃牌/确认/少量选项弹窗）：仅在选项数 `> 1` 且策略不确定时做轻搜索（`8–16 sims`），高置信度（如 `max p > 0.92`）或非 Full 轮按先验采样/贪心快速推进。
2. **`act_build` 13 类建筑分桶候选保底（Category-Stratified Gumbel）**：
   - 面对 `act_build` 平均 50.7 / 最大 192 个落点，先按与网络 `build_cat` 一致的 **13 类建筑桶**（`pavilion`, `kiosk`, `enc1..5`, `petting_zoo`, `small_aqua`, `large_aqua`, `reptile_house`, `aviary`, `other/done`）分组；
   - 每个合法桶内按策略先验保留 Top-2 落点（最多 `≤ 24` 个代表动作）进入 Gumbel-Top-k 根候选池，彻底保证 **5 格大笼子、鸟舍、爬行馆、大水族馆不会被几十个亭子平移坐标挤出搜索视野**；
   - 同理，搜索训练目标仅对进入候选池与未入池动作按 Gumbel Completed-Q 公式无偏构造，且保持动作空间 100% 合法。
3. **搜索树内部（非根层）子决策压缩穿透**：
   - 当模拟离开根节点进入子树时，连续强制单选项自动快进；遇到高置信度执行型子弹窗（非 `turn`、非 `upgrade`、非 `act_build` 类别切换，且先验 `max p >= 0.90`）可直接沿最高先验推进而不额外消耗一次独立展开，使 **`64 sims` 在 `turn` 根节点的有效前瞻深度稳定穿透己方本回合 + 对手下回合 + 己方下一回合（2–3 回合真实战术视界）**。
4. **换人价值符号规则**：
   - 回传路径中，仅当 `child.actor != parent.actor` 时执行 `v = -v`；同玩家连续子决策严格保持同号（配独立单测验证多连动回合符号 100% 正确）。

---

## 5. Phase 3 网络与训练架构（去特权化 + HL-Gauss + KataGo 辅助头）

### 5.1 网络结构（v18，复用已验证主干、升级价值与辅助头）
- **保留已验证主干**：Hex-GNN（3 层）+ Set-Attention（2 层）+ Pre-LN ResTrunk（2 块）+ `hierarchical_actions`（7 类）+ `hierarchical_build`（13 类）。
- **核心升级（彻底修复旧 PPO 价值缺陷）**：
  1. **主价值头彻底去特权化**：主价值 Trunk 仅读取公开+己方私有观测（**物理移除 `priv_*` 输入**），保证训练期与搜索/推理期输入分布 100% 同分布。
  2. **HL-Gauss 分布式价值头（ICML 2024）**：
     - **胜负头**：3-way softmax（`Loss / Draw / Win`），用交叉熵训练；
     - **分差分布头**：51-bin HL-Gauss 分类头预测终局净分差 `my_vp - opp_vp ∈ [-50, +50]`（高斯平滑标准差 `σ = 1.5 bin`），以 KL/交叉熵训练。搜索树叶子价值取 `0.85 * E[win_val] + 0.15 * tanh(E[margin] / 20)`，平滑且单调引导高净胜分。
  3. **KataGo 稠密辅助监督头（仅训练期，推理零开销）**：
     - 预测双方最终 VP、剩余回合数、终局 5 张行动卡升级掩码、保护项目归属；提供密集梯度加速中盘表征收敛。
  4. **v18 编码增量（Phase 3.3 单变量消融接入）**：补齐 `housing`（每只动物所住笼子尺寸与类型、每个笼子内动物特征关联），消除 v17 已知盲区。

### 5.2 紧凑 Replay Buffer 与单卡调度（适配 WSL2 22 GB + RX 9070）
- **紧凑存储**：Replay Buffer 容量默认 `1,000,000` 条样本，存紧凑整数状态+压缩策略目标（`< 1.2 KB/条`，总内存 `~1.2 GB`），而非展开后的 `float32` 大数组；训练采样时由 Rust 线程池实时并行解码为连续 batch tensor。
- **单 GPU 时间片轮转**：
  - 16 核 Rust 搜索线程池持续维护 `512–1024` 局并发自博弈，产出 `B = 512–1024` 推理批次；
  - Python 主线程独占 RX 9070：每消费若干推理批次产出新样本写入 Buffer，即执行固定步数的 `bf16` 训练步（控制样本重用率在 `1.5–3.0×`），并定期同步权重给推理端与 EMA 副本。

---

## 6. 分阶段实施路线与量化验收 Gate（Phase 0 → Phase 4）

### Phase 0：环境扫雷、Workspace 骨架与 Parity 框架（预计 1–2 天）
- [ ] 检查 WSL2 外网/镜像源，安装 Rust stable（`rustup`）与 `maturin`（对接 `/root/arknova-ppo/venv` Python 3.12）；调整 `.wslconfig` 内存至 `22GB`（提示用户合适时机重启生效）。
- [ ] 在 `/root/arknova-rs` 初始化 4-crate Workspace、Git 仓库（`.gitattributes` 锁 LF）、`CARGO_TARGET_DIR=/root/cargo-target/arknova-rs` 与 `scripts/check_oracle_sha.py`。
- [ ] 实现 `arknova-core::rng::PyMt19937` 并写单测验证与 CPython `random.Random` 10,000 次 `shuffle/randrange/choice` **100% 比特一致**。
- [ ] 搭建 `python/parity/check_rust_parity.py` 逐手校验器框架与完整状态快照规范。
- **Phase 0 Gate**：`cargo test` 全绿；`maturin develop --release` 成功导入 Python；Oracle SHA256 校验通过；`PyMt19937` 与 CPython 一致性单测通过。

### Phase 1：`2p Marine + Draft + Promo + map0` 核心规则引擎分层移植
按依赖自底向上分 4 个里程碑，每层即刻配套 Rust 单测 + Python Parity：
- **M1.1 数据表 + `map0` `u64` 位图内核**（`data` + `ids` + `hex`）：
  - 解析 `marine-opening.json`、`marine-maps.json`、`cards.json`（Promo `#281/#282` + `#561`），校验 `N_CARDS = 300` 索引完全一致；
  - 实现 58 格位图邻接、水源/岩石/Build2/边框/贩售亭禁建掩码与全形状旋转镜像预计算表；
  - **M1.1 Gate**：随机生成 1,000 个 `map0` 棋盘状态，全部建筑类型（含水族馆/隧道/独特建筑/`#219` 无视地形/Build 4 变体）的 `legal_placements` 与 `adjacent_terrain` 与 Python **100.00% 零差异**。
- **M1.2 状态机骨架 + 轮抽 + 行动卡主循环 + 休息/终局计分**（`state` + `draft` + `engine` + `actions/{build,cards,association}` + `scoring`）：
  - 完成 `new_game`、`action_draft`、`setup_keep`、`turn`、`turn_end`、`extra_action`、`multiplier_repeat`、`break`（含收入排序帧）、`final_scoring`、`marine_scoring`、`projected_final_vps`、`build/cards/association` 行动卡（含 5 种海扩变体）。
- **M1.3 动物行动 + 全部能力 + 通用效果 + 海扩机制**（`actions/{animals,relocate}` + `effects` + `abilities` + `marine`）：
  - 完成动物打出、水族馆/特殊馆分配、放生/迁移、`_marine_collector` 效果收集重排、礁岩/波浪/标记/掘地/鲨鱼/滑翔/锯木/催眠/盗窃/毒液（含 `_filter_marine_venom` 前瞻门）。
- **M1.4 80 张赞助商 + Promo `#281/#282/#561` + 完整 6 隐藏区 `determinize`**：
  - 完成 `actions/sponsors`、`sponsors.rs`（含 `#280` 搬迁、`#269` 扩建、`#270` 探险、`#274` 终局等全部 80 张海扩赞助商）、`promo.rs` 与 `determinize.rs`。
- **Phase 1 出口 Gate（全部通过才进 Phase 2）**：
  1. 专项规则单测（含 92 张硬编码卡、毒液前瞻、效果收集重排、`#280` 搬迁、Promo、`projected_final_vps`、6 隐藏区零泄漏）**100% 通过**；
  2. **500 局随机策略 + 500 局 `ema_286M.pt` 驱动**（共 1,000 局 `map0` 2p Marine+Draft+Promo）**100.00% 逐手零差异**；
  3. 性能达标：单核纯模拟 **`≥ 50,000 dec/s`**，`state.clone()` **`< 5 μs`**。

### Phase 2：Rust 编码器 + 精确终局求解器 + 批量搜索器挂载 `ema_286M.pt` 验证
- [ ] 实现 `arknova-encode::v17`（与 `encode.py` v17 逐元素 `max_abs_diff == 0.0` 单测，覆盖 100 局随机+策略采样局面）。
- [ ] 实现 `arknova-search::endgame`（零泄漏精确终局求解器）与 `arknova-search::gumbel` + `batch_pool`（16 核多线程攒 `B=512..1024` 大 batch 异步推理）。
- [ ] 强制单测：验证搜索树**同人子决策不翻号 / 换人翻号**、**`act_build` 13 类分桶保底**、**全阶段 6 隐藏区零泄漏**。
- **Phase 2 出口 Gate（注意：不拿 `ema_286M` 中盘搜索胜率作生死门）**：
  1. `v17` 编码器逐元素 `max_abs_diff == 0.0`；
  2. `RustEndgameBot` 挂载 `ema_286M.pt` 与 Python `EndgameOnlyPolicyBot` 同种子确定化结果一致，单局耗时从 `22.8s` 压至 **`< 1.0s/局`**，且对纯 `ema_286M.pt` 复现正向胜率（`N >= 100` 对称发牌）；
  3. 16 核 Rust + RX 9070 `B=512..1024` 端到端有效自博弈推理吞吐实测 **`≥ 35,000 evals/s`**，无 ROCm hang/OOM。

### Phase 3：本地 7950X + RX 9070 Gumbel AlphaZero 训练闭环（严格单变量消融）
- **Step 3.1（纯净核心闭环验证）**：
  - 启动 **去特权 HL-Gauss 主价值头 + 分层预算/建造分桶 Gumbel AZ（先不开 KataGo 辅助头、先用 v17 编码）** 从零自博弈训练；
  - 实时追踪：按回合段分桶（`T≤12 / 13–24 / ≥25`）的 Brier Score / ECE / 分差 MAE，以及每 N 小时对固定锚点 `ema_286M.pt`（Greedy）的 `N=100` 对称胜率。
- **Step 3.2（单变量消融：KataGo 稠密辅助头）**：
  - 仅开启 KataGo 辅助监督头（双方最终 VP、剩余回合、升级掩码、项目归属），同算力对比样本效率与对抗胜率。
- **Step 3.3（单变量消融：v18 `housing` 特征 & 搜索深度/压缩参数）**：
  - 单变量验证 `housing` 编码增量与 `turn` 节点 `64 vs 96 sims` 增益。
- **Phase 3 出口 Gate（全部满足才扩 25 图）**：
  1. **真实对抗达标**：`N >= 100` 对称换边发牌，新模型对阵 **`ema_286M.pt`（Greedy）** 稳定 **`> 55% (p < 0.05)`**（阶段目标冲击 `70%+`），并对阵 **`ema_286M.pt`（EndgameOnly）** 稳定 **`> 55% (p < 0.05)`**；
  2. **价值校准达标**：中盘（`T=13–24`）与后盘（`T≥25`）非特权价值头 Brier Score 与分差 MAE 显著优于旧基线且校准曲线平滑；
  3. **行为审计达标**：零人为奖励塑形下，通过 `audit_phase0.py` 验证策略探索健康（打破 0% 五格建筑 / 0% 赞助 II / 极端亭子海锁定，或若模型以更优方式稳定击败 `ema_286M` 达到 70%+ 则以真实棋力为最高判据）。

### Phase 4：全 25 图泛化与推理期多世界搜索（冲击 BGA 500+ Elo）
- [ ] 在 Slice 1 闭环已证明强于 PPO 的前提下，补齐其余 24 张地图的 `map_rules` 与 `map0..plan14` 25 图 Parity（每图 `≥ 50` 局 100% 零差异）。
- [ ] 全 25 图均衡采样训练 + 跨图 Elo 追踪（复用 `ema_289M.pt` / 25 图基线锚点）。
- [ ] 推理期集成 **多世界 Root Determinization（4–8 独立世界并行 Gumbel 汇总）+ Rust 精确终局求解器**，实现本地秒级强力落子。

---

## 7. 下一阶段立即执行清单（Phase 0）
1. 核验 WSL2 外网/镜像连通性，安装 Rust stable（`rustup`）与 `maturin`；
2. 调整 `.wslconfig` 内存上限建议（不强制立即重启 WSL2，不影响 Phase 0–2）；
3. 创建 `/root/arknova-rs` Workspace 骨架、`scripts/env.sh`、`scripts/check_oracle_sha.py`；
4. 实现并通过 `PyMt19937` 全兼容单测与 `python/parity/check_rust_parity.py` 契约框架；
5. 随后直接进入 **M1.1（数据加载 + `map0` `u64` 位图内核 + 1,000 棋盘 Parity 验证）**。
