# Ark Nova AI 全流程（神经网络训练 + 搜索）优化交接文档（共享 Colab A100 协作版）

> **交接时间**：`2026-12-13 18:25 (UTC+8)`
> **适用对象**：新开研究对话——负责**端到端优化神经网络架构、强化学习训练流水线、价值/信念校准与搜索融合全流程**（请同时结合搜索对话给出的交接文档，共同形成完整优化路线）。
> **当前并行主线（由原训练对话继续运行，切勿干扰）**：
> - 本地 `RX 9070`（WSL2）：10 图专精队列（当前 `plan7a`）
> - Colab `L4 #1`（`runtimes/r-e91622d5-3104-49cf-a38f-dbf7c70faa0b`）：10 图专精队列（当前 `plan2a`）
> - **共享 Colab `A100 #2`（`runtimes/arknova-a100-spec-2`）**：本机同时运行 10 图专精队列（当前 `plan6a`）+ **供本新对话开第二个独立 Session 做全流程优化研究**。

---

## 一、共享 Colab A100 接入规范与绝对安全红线（最优先！）

### 1.1 共享实例基本信息与实时资源余量
- **Runtime ID**：`runtimes/arknova-a100-spec-2`（**请直接复用，不要新建 GPU 实例**——当前 Colab Pro+ 账号并发 GPU 上限为 2 台，且已占满）。
- **硬件规格**：`NVIDIA A100-SXM4-40GB` / `12 vCPU` / `83 GiB RAM` / `236 GiB Disk` / `Python 3.13` / `PyTorch 2.14.1+cu130` / `rustc 1.100.1` / `maturin 1.16.0`。
- **实测空闲余量**（`plan6a` 满载运行时）：
  - **VRAM**：`plan6a` 仅占 `3.4 GiB`，**剩余 `37.5 GiB` 可用**；
  - **GPU 算力 / 功耗**：`plan6a` 仅占 `~45%` / `84.5 W`（A100 上限 `400 W`）；
  - **CPU**：12 vCPU 的 15 分钟平均 `loadavg` 仅 **`2.04`**（间歇性 Rust 步进，均闲 `~9–10 vCPU`）；
  - **RAM / 磁盘**：剩余 **`78 GiB RAM`**、**`233 GiB Disk`**。

### 1.2 六条硬隔离红线（违反将导致主线训练卡死或崩溃）
1. **独立 Jupyter Session**：通过 `create_session(parent="runtimes/arknova-a100-spec-2", sessionId="opt-pipeline")` 开新 Session；**严禁触碰原对话的 `matrix-bench` Session**，也**严禁 `kill` 或干扰后台 `train_ppo.py`（当前 `plan6a`，父进程 `run_plan6a.sh`）**。
2. **独立代码与输出目录**：**严禁修改 `/content/arknova-rs`、`/content/arknova_work/`、`/content/oracle`、`/ema_3000M.pt`**。请先将 `/content/arknova-rs` 复制一份到你自己的独立目录：
   ```bash
   cp -a /content/arknova-rs /content/research_opt
   mkdir -p /content/research_opt_runs
   ```
   若修改了 Rust 引擎并重新编译 `arknova_rs` wheel，**严禁 `pip install --force-reinstall` 覆盖全局 site-packages**（否则可能影响主线下次启动）；请安装到独立目录（`pip install --no-deps --target /content/research_opt/pylibs ...`）并通过 `PYTHONPATH=/content/research_opt/pylibs:/content/research_opt` 加载！
3. **⚠️ 必须绕开 `gpu_heavy_lock` 文件锁（最容易踩坑！）**：
   - 后台 `plan6a` 持续持有 `python/gpu_lock.py` 的默认锁文件（`/mnt/f/OpenAI/.../.coop_locks/gpu_heavy.lock` 或 `/tmp/coop_locks/gpu_heavy.lock`）。
   - 如果你在 `/content/research_opt` 中直接调用 `train_ppo.py` / `eval_ladder.py` / `fit_vobs.py`，**会无限期阻塞等锁**！请在你的独立副本 `/content/research_opt/python/gpu_lock.py` 中改用独立锁路径（如 `/tmp/coop_locks/opt_session2.lock`）或显式跳过锁。
4. **共享资源预算护栏**：
   - 显存占用控制在 **`≤ 28 – 30 GiB`**（留足安全余量，避免 OOM 连带杀掉主线训练）；
   - CPU 线程数控制在 **`≤ 6` 线程**（Rust 编译 `CARGO_BUILD_JOBS=6`、并行 rollout `--threads 4..6`），保证双方平稳共存；
   - **绝对不触碰**：本地 `RX 9070` GPU / 本地 WSL2 训练进程、Colab `L4 #1`（`r-e91622d5`）、端口 `8787` / `18793`、只读冻结的 37 文件 Python Oracle（`SHA256 = 2ed3b93d7907f18f59b82b103d55ae07f9078824e9cd18e93dd7edc4080e32d`）。
5. **⚠️ 24 小时强回收倒计时（极重要！）**：
   - `runtimes/arknova-a100-spec-2` 创建于 **`2026-12-13 02:42 (UTC+8)`**，**将于 `2026-12-14 02:42`（剩余约 8 小时）被 Colab 强制回收**！
   - 原训练对话已切换为**“23:50 仅备份 `plan6a` 不自动删机，等待用户确认后再删”**，绝不会误删你的 Session；
   - **请务必在 `2026-12-14 02:00` 前把你的关键代码、实验日志、评估 JSON 和检查点全部通过 HTTP proxy 下载回本地 NTFS / 工作区**！
6. **代码与外发红线**：严禁 `git push` 到远端；严禁直接写 Google Drive；本地只读查阅源码，实验产物写入独立子目录（如 `f:\ark nova ai\research\arknova-rs\runs\opt_*` 或你自己的 scratch 目录）。

---

## 二、当前工程基线、代码结构与核心资产清单

### 2.1 Rust 核心引擎与 100% Parity 状态
- **代码位置**：
  - 共享 A100 只读源：`/content/arknova-rs`（commit `c218094`）+ `/content/oracle`（冻结 Python Oracle）
  - 本地 WSL2 权威仓库：`/root/arknova-rs`（commit `c218094`）
  - 本地工作区：`f:\ark nova ai\research\arknova-rs\`
  - 规范 NTFS 归档根：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-rs\runs\`
- **锁定规则与范围**：`2p Marine Worlds + Draft + Promo`，覆盖全部 **10 张官方地图**（`map0`, `plana`, `plan1a`–`plan8a`），已完整支持**同图与异图对局**（`state.seat_maps: [MapId; 2]` + `state.map_id_for(seat)`）。
- **Parity 硬门禁**：`cargo test --workspace` 22/22 PASS、`cargo clippy -D warnings` 0 warnings；**90 对全异图组合 Rust ↔ Python Oracle 逐手 Parity 全部通过（`90/90` 完赛、`57,779` 步、`5,084` 次观测比对、`max_obs_diff = 0.00e+00`）**。
- **核心 PyO3 接口（`arknova_rs`）**：
  - `PpoVecEnv`：高吞吐多池并行环境，支持 `map_pool`、`opp_map_pool`、`opp_map_weights`、`asym_selfplay_prob`、`v18_housing`、`privileged`、`pool_fraction`。
  - `HeadToHeadRunner`：成对同发牌交换先后手高速评测器（支持 `map_pool` + `b_map_pool`、`a_sims/b_sims` Gumbel 搜索、A100 上 M4 Greedy 可达 `43–46 games/s`）。
  - `GumbelBatchPool`：Rust 侧批量 Gumbel Sequential Halving + 多世界 Determinization 搜索池（详情请同时参阅搜索对话交接文档及 [SEARCH_RESEARCH_HANDOFF_V2.md](file:///f:/ark%20nova%20ai/SEARCH_RESEARCH_HANDOFF_V2.md)）。
- **编码器版本**：`v18`（含住房/围栏几何信息、双方地图格特征、合法动作特征，以及仅用于训练特权 Critic `V_world` 的特权槽位）。

### 2.2 现有模型架构与最强检查点清单

| 系列 | 架构规格 | 参数量 | 代表检查点与本地 NTFS 路径 | 核心棋力（严格留出集 `seed=20262000 / 20261209`, 0-sim Greedy） |
| :--- | :--- | :---: | :--- | :--- |
| **`M3v3`（`map0` 专精）** | `card=96, opt=128, pol=192, trunk=512x2, SetFiLM(12q,4h), HexGNN(1L,32d)` | `6.0M` | `r1_m3v3_champ_3b_colab/ema_3000M.pt` + `ema_3000M_vobs.pt` | 当前纯 `map0` 最高标杆（3.00B 决策） |
| **`M4`（10 图通用 3B）** | `card=128, opt=160, pol=224, trunk=640x3, SetFiLM(12q,4h), HexGNN(2L,48d,3hop)` + `aux` + `V_world` + 后置 `V_obs` | `10.9M` | **`r2_m4_10map_3b/ema_3000M.pt` + `ema_3000M_vobs.pt`**（A100 上已有 `/ema_3000M.pt`, `sha=1788a797c32c`） | 10 图 vs `map0 3B` **`91.0% (+34.05 VP)`**；10 图 vs `M4 2B` `58.5% (+5.99 VP)`；纯 `map0` vs `map0 1B` `54.9%`，vs `map0 3B` `36.6% (-6.72 VP)`；`V_obs ECE=1.49%, brier=0.1194, ev_win=0.519, ev_mgn=0.716` |
| **`M4` 单图专精（已完工 2/10）** | 从 `M4 3B` 微调 `1.00B`（50% 同图自博弈 + 50% 校准 40% 胜率异图冻结合对手） | `10.9M` | `r6_m4_spec_map0/{ema_1000M.pt, ema_1000M_vobs.pt}`<br>`r6_m4_spec_plan3a/{ema_1000M.pt, ema_1000M_vobs.pt}` | **`map0`**：镜像 vs `M4 3B` **`61.0% (+5.79 VP)`**，异图 vs 9 图 `M4 3B` **`85.0% (+26.16 VP)`**，vs `map0 3B` `44.2% (-2.68 VP)`，`V_obs ECE=0.89%`。<br>**`plan3a`**：镜像 vs `M4 3B` **`63.2% (+5.29 VP)`**，异图 vs 8 图 `M4 3B` **`62.3% (+6.38 VP)`** |
| **方向 B（`Sponsors II` 流派）** | `M3v3`，前 `100M` 强制 `25%` 体验 `Sponsors II` + 升级熵加成，后 `160M` 零强制纯自由收敛 | `6.0M` | `r4_m3v3_spon2_unlock/{ema_286M.pt, ema_300M.pt}` | 打破主线 3B `SponII=0%` 盲区，纯自由阶段仍 `100%` 走 `[Cards II, Animals II, Assoc II, Sponsors II]`（弃 `Build II`）；同预算 286M 对 `r1_286M` **`46.0% (-1.24 VP)`**，均局快 `0.9` 回合，首项目早 `1.7` 回合（`T19.6`），亭子仅 `21%`（vs `38%`） |

### 2.3 98,000 局 A100 高精度 10 图真实强度阶梯（`M4 3.00B`, `trunc=0`）
已存 A100 `/content/eval_out/map_strength_matrix_a100.json`（每对 `2,000–3,000` 局，单图标准误 `≤ ±0.35%`）：
- **让子图 T0/T1**：`plana`（vs 9 图 **`93.69% / +35.88 VP`**）>> `map0`（vs 9 图 **`79.48% / +20.60 VP`**，vs `plana` `24.0%`）
- **8 张标准比赛图内部强度**：`plan7a (59.99%, +5.54)` > `plan3a (58.20%, +4.93)` > `plan2a (53.25%, +2.00)` > `plan4a (52.60%, +1.73)` > `plan5a (47.43%, -1.52)` > `plan8a (45.00%, -3.13)` > `plan1a (42.16%, -4.02)` > `plan6a (41.37%, -5.52)`。

---

## 三、两个月实战踩坑血泪史（严禁重踩！）

以下均为经过严格留出集或 A/B 实验证伪的**高代价死胡同**：

1. **严禁把 `minibatch_size` 从 `2048` 拉大到 `4096`**
   - 曾导致每决策 SGD 更新次数腰斩（`E1-v2` 实验），样本效率直接崩塌（甚至不如早期纯自博弈）。
2. **严禁使用非零和/大权重速度塑形奖励或未退火净胜分奖励**
   - 例如仅赢球给 `+3`、输球给 `-1`（`E1-v2`）：诱发高方差赌博策略、扭曲胜率校准、严重拉低纯胜率；纯终局胜负（`+1 / -1 / 0`）或早期短程退火至 `0` 的净胜分才是稳健基线。
3. **严禁让训练对手池落入 `< 25%` 碾压区或混入 `plana` 碾压局**
   - Phase 0 用 10 图随机全对异图热身 `150M` 时，`plana vs 1a–8a` 95–97% 碾压局导致有效策略梯度消失并拉爆价值方差，最终使 `M4 3B` 在同图留出集**显著回退 `-3.85 VP (p=0.0012)`**！训练对手胜率甜点区间为 **`40% – 50%`**。
4. **严禁对已收敛大模型冷启 AdamW 后用高 LR（`≥ 1e-4`）或抬高熵系数**
   - 同样是 Phase 0 回退的另一主因；改用温和微调（`lr=7.5e-5 → 2.0e-5`, `warmup=128`, `ent=0.0060 → 0.0045`, `ema=0.994`）后，单图专精直接取得 `+5.3 ~ +5.8 VP` 双向正增益。
5. **严禁在强弱悬殊多图池使用逐图高斯 PFSP（`exp(-|wr_m - 0.40| / tau)`）**
   - 实测 20 个 update 内就会因单张 Boss 图（如 `map0` 胜率 `16%`）偏离 `40%` 而把 Boss 图权重砍半，反而让整体胜率漂高偏离目标；需用静态精确配比或基于**整体加权胜率**的闭环控制器。
6. **严禁混用 `V_world`（特权 Critic）与 `V_obs`（严格去特权 Critic）**
   - 训练期 Critic `V_world` 可见暗牌/对手手牌以压低 GAE 方差；但**任何搜索（Gumbel / MCTS / Determinization）必须严格使用 `V_obs`（`v_obs_priv_leak = 0.0`）**，严禁作弊泄露隐藏信息！
7. **严禁在训练/选参/`fit_vobs` 中触碰三大保留留出集种子**
   - **`20261209`、`20261219`、`20262000`** 严格保留作最终公平验收；所有开发/调参/快检请使用 `20261300` 或 `20300000+` 独立区段。
8. **明确硬件瓶颈差异（CUDA vs ROCm）**
   - 在共享 A100（12 vCPU + CUDA）上，`M4` 全编译（`--fused-adam --compile-set-blocks --compile-hex-gnn --compile-trunks --compile-opp`）稳态约 `21.5k – 22.2k L_dec/s`，**耗时结构为串行 `roll ≈ 1.60s + trn ≈ 1.28s`（GPU 仅用 45%，CPU 均闲 ~80%）**；
   - 本地 RX 9070（ROCm）完全相反：禁 `--fused-adam`、禁 `--compile-hex-gnn` / `--compile-trunks`，仅开 `--compile-set-blocks --compile-opp` 最快（`27.5–29.4k L_dec/s`）。

---

## 四、高杠杆全流程优化方向建议（供新对话结合搜索交接文档统筹规划）

目前主线系统仍是**“纯 0-sim 无模型 PPO + 后置 2.6M 离线拟合 `V_obs` + 推理期外挂 Gumbel 搜索”**的三段割裂架构，全流程存在巨大的结构性提效与棋力天花板突破空间：

### 方向 1：搜索反哺训练闭环（Search-Guided Policy Improvement / Gumbel AlphaZero / Expert Iteration）
- **痛点**：目前训练全程 0-sim，推理期 Gumbel K=4 已能稳定反超 Greedy `+8–15%`，但搜索产生的更强策略分布与更准价值从未回流给神经网络。
- **机会**：
  - 在 Rust `GumbelBatchPool` 上构建低成本 **Reanalyze / 混合搜索-PPO / Gumbel-AZ 策略蒸馏**（如仅对高分支关键决策点——Draft、升级、保护项目、建造、终局最后 6 回合——跑 K=4/8 搜索，用搜索改进后的 $\pi_{\text{search}}$ 与 $Q_{\text{search}}$ 作为 KL/CE 正则或目标蒸馏进网络）；
  - 或对已训练好的强模型（`M4 3B` / 专精模型）做 **搜索自博弈蒸馏迭代**，直接验证单位 GPU-hour 的 ELO 增益是否远超纯 PPO！

### 方向 2：训练吞吐与样本效率架构重构（当前 A100 仅发挥了 ~25% 潜力！）
- **吞吐瓶颈**：当前 `train_ppo.py` 中 CPU Rust rollout（`1.6s`）与 GPU SGD 更新（`1.3s`）**严格串行**，且 A100 40GB 仅用了 `3.4 GB`、`84 W`！
  - **异步双缓冲流水线（Async Rollout/Learner Overlap）**：利用 `1-step off-policy` + V-trace / PPO importance clipping 让 CPU 采集下一批 rollout 与 GPU 训练上一批完全并行，在相同 12 vCPU 上即可直接提速 **`+40% – 60%`**！
  - **CUDA Graph / 融合编码器 / 减少 Python-Rust-CUDA 小同步开销**：剖析 `roll=1.6s` 中 Rust 步进 vs PyTorch 推理 vs D2H/H2D 拷贝占比。
- **样本效率瓶颈**：当前 `epochs=1`（只看一次数据就丢弃），探索 **KL 自适应多 epoch / 轻量 Off-Policy Replay / 价值网络多步拟合（独立 value buffer 或 EMA 稳定目标）**，看能否把达到同等棋力的决策量压缩 `2×–3×`。

### 方向 3：端到端 `V_obs`、分布价值头（HL-Gauss / Two-Hot）与信念建模
- **痛点**：当前 `V_obs` 仅在训练结束后用 `40` 次 rollout（`2.6M` 决策）仓促冻结拟合，且为标量 MSE 回归；同时搜索中的 Determinization 是均匀随机发暗牌，未建模对手已展示信息/拿牌偏好的后验信念。
- **机会**：
  - **训练期同步在线蒸馏 `V_obs`**（`stop_gradient` 挂在共享表征上，实时从 `V_world` + 终局回报蒸馏，享有 `1B+` 决策数据量而非 `2.6M`！）；
  - 测试 **HL-Gauss / Categorical Distributional Value Head**（改善 `VP` 净胜分与胜率尾部校准，降低搜索叶节点高估）；
  - 与搜索侧联合设计 **Opponent Belief Head / 策略先验剪枝 / 动态仿真预算分配**。

### 方向 4：神经网络架构升级（突破 `M4 10.9M` 表征瓶颈）
- 当前 `M4` 仅 `10.9M` 参数，使用 `SetFiLM`（手牌/展示牌/动物园牌各自独立池化）+ `2-layer HexGNN` + `MLP Trunk`：
  - 缺少**手牌 ↔ 展示区 ↔ 已打出赞助/动物 ↔ 保护项目 ↔ 地图空位**之间的显式 **Cross-Attention / Transformer 交互**（Ark Nova 核心是高阶牌间 Combo 与地图地形协同）；
  - 缺少**动作卡槽位（1–5 强度序）与未来回合规划的结构化建模**；
  - 可在 `100M – 200M` 短跑快验上对比架构迭代的 **同算力/同决策 ELO 曲线**（A100 40GB 上跑中大型 Transformer 几乎零额外延迟！）。

### 方向 5：打破“单一升级均衡”——条件化 `Sponsors II` + `Build II` 融合策略
- 方向 B 已证明 `[Cards II, Animals II, Assoc II, Sponsors II]`（`r4_m3v3_spon2_unlock`）是一套仅差 `1.2 VP` 且更快的完整独立流派，而主线 3B 是 `100% Build II`。
- 若网络能学会**根据开局手牌与地图条件选择升级路线**（通过搜索开局探索、多流派策略蒸馏或 League 对战），有望在纯棋力与抗针对性上实现代际跃升。

---

## 五、统一公平验收口径（避免自欺欺人）

1. **快验开发集**：所有消融与迭代先在 `seed=20261300`（或 `20300000+`）上用成对 `HeadToHeadRunner`（`100–200 deals = 200–400 games`，`fail=0, trunc=0`）快速验证。
2. **最终留出门禁**：只有通过快验的候选方案，才在严格留出集 **`seed=20261209`（200g）+ `seed=20262000`（400g）** 上与冻结基线（`M4 3B` / `map0 3B` / `r6_m4_spec_*`）正面成对评测，报告 **`WR (95% CI)`、`paired_VP ± SE (t, p)`、均局回合数、吞吐（`dec/s` & `ELO / GPU-hour`）**。
3. **搜索公平硬门禁**：任何带搜索的模型必须通过 `frozen_drift == 0.0` 与 `v_obs_priv_leak == 0.0` 零泄露校验，评测时严格开启 `--a-obs-value`，并与同等思考时间/仿真预算下的现有搜索基线（见搜索对话交接文档）对比。

---

## 六、新对话开局 5 步快速启动清单

1. **先读两份交接文档**：本文档 + 搜索对话最新交接文档（以及必要时参阅 [SEARCH_RESEARCH_HANDOFF_V2.md](file:///f:/ark%20nova%20ai/SEARCH_RESEARCH_HANDOFF_V2.md)）。
2. **确认共享 A100 状态**：调用 `list_runtimes` 确认 `runtimes/arknova-a100-spec-2`，用新 `sessionId`（如 `opt-pipeline`）接入，**绝不碰 `matrix-bench`**。
3. **建立隔离工作区**：在 A100 上 `cp -a /content/arknova-rs /content/research_opt`，修改其中的 `python/gpu_lock.py` 指向独立锁文件，验证 `nvidia-smi` 与 `python3 -c 'import arknova_rs'` 正常。
4. **先做 Profiling 摸底（10 分钟）**：在独立工作区剖析当前 `M4` 训练步耗时分解（Rust rollout vs 推理 vs 拷贝 vs 反向）以及搜索+推理联合瓶颈，结合搜索交接文档定出收益最高的 Top 2–3 实验。
5. **盯紧 `2026-12-14 02:00` 备份线**：所有实验脚本每步自动落盘，并在 `02:00` 前回传本地，避免 `02:42` Colab 24h 强制回收丢进度。
