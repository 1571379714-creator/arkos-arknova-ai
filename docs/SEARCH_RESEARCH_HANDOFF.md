# Ark Nova AI — 新搜索方向研究交接文档（独立新对话 + 全新 Colab L4 实例）

> **交接生成时间**：`2026-12-11 11:20 (+08:00)`  
> **目标读者**：即将在**新对话**与**全新 Colab L4 实例**中开展推理搜索 / 规划算法研究的新 Agent 与用户。  
> **核心原则**：本交接文档对应的工作流与**原训练对话完全隔离、互不干扰**；请先通读第 1 节隔离红线再执行任何工具调用。

---

## 1. 最高优先级：跨对话资源与文件绝对隔离红线

原对话目前正在**同时运行两项长程训练任务**，请严格遵守以下隔离边界，**绝对不要干扰**：

| 资源 / 路径 | 原对话占用状态 | 新对话权限与铁律 |
| :--- | :--- | :--- |
| **本地 GPU（RX 9070, 15.8 GB）** | **被原对话独占**（`r2_m4_10map_1b` 10 图扩容训练中，当前 `748M/1B`，预计 `~13:45` 完成，持有 `.coop_locks/gpu_heavy.lock`） | **严禁使用本地 GPU**！所有推理/搜索实验、评测、基准均在新 Colab L4 上运行。 |
| **原 Colab L4 实例** `runtimes/arknova-l4-map0-3b` | **被原对话独占**（`map0` `1B → 3B` 续训中，`PID=5994`，当前 `>1.72B`） | **绝对禁止触碰**（严禁 `execute_code` / `delete_runtime` / 上传或覆盖文件）。请调用 `colab:create_runtime` **新建独立 L4 实例**（建议命名如 `arknova-l4-search`）。 |
| **WSL 主仓库** `/root/arknova-rs` | **原对话使用中**（当前分支 `main`，commit `5f59b7b`） | **只读不写**！严禁修改 `/root/arknova-rs` 源码或运行 `maturin develop` 覆盖其 venv 中的 `arknova_rs.so`。 |
| **NTFS 代码归档** `research/arknova-rs/` | 原对话镜像目录 | **只读**（可读取权重文件上传至新 L4）。新对话若需把实验代码/报告存回本地，请写入**独立新目录**（如 `research/arknova-search-exp/`）。 |
| **冻结 Python Oracle** `research/python-marine-draft-20261114/` | 权威真值源（37 核心文件 SHA256 `2ed3b93d7907f18f59b82b103d55ae07f59078824e9cd18e93dd7edc4080e32d`） | **永久只读冻结**，严禁修改任何规则文件。 |
| **本机端口 `8787`、`18793` 及本地 Google Drive 同步盘** | 系统/在线服务红线 | **绝对禁止触碰**。Colab 文件传输一律通过 `colab:get_runtime` 返回的 HTTPS URL + Token 走 PowerShell 直传。 |

### 六条工程铁律（与主线一致）
1. **引擎 Parity 铁律**：任何涉及规则/状态推进/determinize 的修改，必须与冻结 Python Oracle 保持 100% 0-diff Parity（`python/parity/check_10map_parity.py`）。
2. **冻结 Oracle 不可变**：绝不改 `python-marine-draft-20261114`。
3. **零信息泄露（Zero-Leak 铁律 #5 — 搜索研究生命线！）**：
   - `V_world`（特权估值头）**只能**在已经 `determinize()` 采样完成的想象世界里调用，**绝对禁止**直接吃真实未确定化状态的 `priv_*`！
   - 任何新搜索算法必须通过 **6 隐藏区变异零泄露测试**（修改对手手牌、对手终局卡、牌堆顺序、对手公开/私有隐藏信息等 6 个隐藏区后，真实决策输出 `max_abs_diff == 0.00e+00`；参考 `crates/arknova-search/src/lib.rs` 中 `gumbel_search_zero_leak_all_6_zones_across_4_phases`）。
4. **评测诚实性与种子隔离**：
   - **Dev 调参/消融种子**：`seed=20261300`（`N=100` 对 = 200 局），或自定义 `20263000+` 段。
   - **神圣留出验收种子（严禁用于调参/挑超参！）**：主门禁 `seed=20261209`（`N=100` 对 = 200 局）、独立复核门禁 `seed=20262000`（`N=200` 对 = 400 局）。
   - **等算力 / 耗时透明**：每项搜索对照必须同时报告 **WR (95% CI)、配对净胜 VP ± SE (`t`, `p`)、fail/trunc、平均耗时（ms/decision & s/game）、平均 NN 前向次数/步**。
5. **零奖励塑形 / 真实胜负评测**：所有对弈必须打到真实自然终局（`over == True`，`trunc == 0`），禁止用中间启发式替代终局胜率验收。
6. **只做本地 git 提交**：切勿向任何远端仓库 `git push`。

---

## 2. 现有代码资产、引擎能力与最强模型权重清单

### 2.1 一键独立源码包（推荐直接上传至新 Colab L4）
- **路径**：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\colab_l4_1b_to_3b\arknova_rs_colab_src.tar.gz`（约 `1.78 MB`）
- **内容**：对应主线最新稳定提交 `5f59b7b`，打包了完整 `arknova-rs/`（Rust 4 crates + `python/` + `scripts/`）以及只读冻结 `oracle/`（`arknova/` + `data/`）。
- **已内置关键能力与修复**：
  - **2p Marine Worlds + Action Draft + Promo（`arcade`, `dice-tower-2024`）全 10 图（镜像同图）**：`map0, plana, plan1a, plan2a, plan3a, plan4a, plan5a, plan6a, plan7a, plan8a`。
  - 已通过 **300 局 / 192,546 步决策 / 32,726 次观测张量** 冻结 Oracle Parity（**0 差异，`max_obs_diff = 0.00e+00`**）+ **100,000 局（~6,000 万步）全 10 图压测 0 空动作、0 panic**。
  - 已修复 PyTorch 2.14（Colab 默认 `PyTorch 2.14.1+cu130`）单选项 `log_softmax` 次梯度 bug（`total.clamp_min(1e-12).log()`）。
  - `HeadToHeadRunner` 与 `eval_ladder.py` 原生支持 `--map-pool map0` 或 `--map-pool 10maps`（并输出分图 WR/VP 明细），`model_ppo.py` 对非 `map0` 自动切换 `fixed_board_id=None`。

### 2.2 代码结构地图（搜索研究核心文件）

| 模块路径 | 行数 | 职责说明 |
| :--- | ---: | :--- |
| `crates/arknova-core/src/determinize.rs` | ~450 | 信息集确定化（6 大隐藏区一致重采样，带零泄露单测） |
| `crates/arknova-core/src/engine.rs` | ~2400 | 纯 Rust 状态机、`legal_options`、`step_trusted`、`new_game_with_map` |
| `crates/arknova-encode/src/v17.rs` | ~1100 | `v17`/`v18_housing` 无损编码（支持 `privileged=true/false` 与 packed/unpacked） |
| **`crates/arknova-search/src/gumbel.rs`** | **1019** | **现役核心搜索**：多世界确定化 Gumbel Sequential Halving MCTS（`GumbelConfig`, `GumbelSearch`, root-pooling, `c_scale`, `q_rescale_floor`） |
| **`crates/arknova-search/src/buckets.rs`** | **231** | `act_build` 13 桶分层候选过滤（防止大量小建筑淹没 4-5 格大笼子与特殊馆） |
| **`crates/arknova-search/src/endgame.rs`** | **1411** | 旧版残局专用 Beam/Rollout 搜索框架（`advance_forced` 工具也在此文件；残局策略可重构升级） |
| **`crates/arknova-search/src/eval_match.rs`** | **527** | 纯 Rust 高并发对战引擎 `HeadToHeadRunner`（200–400 局并发打牌、自动凑批给 GPU、支持 `Greedy`/`Gumbel` 与 10 图镜像配对） |
| **`crates/arknova-py/src/search_bindings.rs`** | **660** | PyO3 绑定：`HeadToHeadRunner`、搜索配置参数、零拷贝批次输出 |
| **`python/ppo/model_ppo.py`** | **2213** | `FastArkNovaPPONet`（支持 `forward_act` / `forward_value`，双估值头 `V_world` + 独立零泄露 `V_obs` + `margin` VP 分差头） |
| **`python/ppo/eval_ladder.py`** | **1090** | 标准化配对对战评测入口（内置统计检验 CI/t/p、行为健康审计、分图统计、支持 `--a-sims`/`--a-obs-value`/`--a-leaf-mgn-w` 等搜索参数） |
| **`python/ppo/fit_vobs.py`** | **443** | 冻结策略后训练校准 `V_obs` 头（特权蒸馏 + 真实 MC，48 秒完成，零漂移、零泄露） |

### 2.3 现成最强模型权重（位于 Windows NTFS，均经过 SHA256 校验）

根目录简称 `<RUNS>` = `F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-rs\runs`

1. **【主力推荐基线】`1B` `map0` 冠军（`M3v3`，`5,998,662` 参数，`v18_housing`）** — 目录：`<RUNS>\r1_m3v3_champ_1b\`
   - **`ema_1000M_vobs.pt`**（**34 MB，搜索研究首选！**）：
     - SHA256：`0e25cdc5d2105512bfdc66e9788df593dc5471cea1d830ab3bb44456091c3d53`
     - 同时包含：**原策略网络**（`frozen_drift = 0.0`）+ **特权估值头 `V_world` / `M_world`**（`ev_win ≈ +0.90, ev_mgn ≈ +0.94`）+ **独立公开信息估值头 `V_obs` / `M_obs`**（`ECE = 1.22%`, `v_obs_priv_leak = 0.00e+00`）！
     - 一个权重即可自由切换/对比 `V_obs`、`V_world@K-det` 与双头融合算法！
   - **`ema_1000M.pt`**（48 MB，SHA256 `6489906a...`）：纯 EMA 冠军（无 `V_obs` 头）。
2. **【进阶更强权重】Colab L4 `1B → 3B` 续训检查点（`map0`，`M3v3 6.0M`）** — 目录：`<RUNS>\r1_m3v3_champ_3b_colab\`
   - 已同步到本地的里程碑：`ema_1050M.pt`, `ema_1100M.pt`, `ema_1150M.pt`, `ema_1200M.pt`, `ema_1300M.pt`, `ema_1400M.pt`, `ema_1500M.pt`, `ema_1550M.pt`, `ema_1600M.pt`, **`ema_1700M.pt`**（48 MB，后续每 ~90 分钟原对话会自动增量同步 `1800M..3000M` 到此目录；注意这些尚未跑 `fit_vobs.py`，在新 L4 上跑 `fit_vobs.py` 仅需 ~1 分钟即可加上 `V_obs` 头）。
3. **【10 图通用扩容权重（今日 `~13:45` 完成后可用）】`r2_m4_10map_1b`（`M4`，`10,909,734` 参数，10 图镜像）**：
   - 架构：`48d 2L-3hop MixHop + 128d set_film(12q) + 160/224/640×3`，`fixed_board_id=None`。
   - 截至 `11:18` 已训练至 `748M/1B`（`VP=+13.0, T=35.5, Proj=2.43, Enc4=0.15–0.61`），完成并归档至 `<RUNS>\r2_m4_10map_1b\` 后即可用来验证新搜索算法在 **全 10 图** 上的泛化能力！
4. **【历史参考阶梯对手】**：
   - `290M` 冠军：`<RUNS>\r1_m3v3_champ_290m\final.pt`（与 `ema_286M_vobs.pt`）
   - 历史 `u286m` / `step39_gumbel` / `step40_gumbel` 路径已硬编码在 `eval_ladder.py` 的 `LADDER_RUNGS` 中（若在新 L4 上仅测自对弈 / 新旧搜索对打，只需上传 `ema_1000M_vobs.pt` 即可！）。

---

## 3. 当前搜索基线战绩与核心诊断（为什么要研究新搜索方向？）

### 3.1 `1B` 模型已验证的留出战绩（`map0`，`fail=0, trunc=0`）

| 对阵（Model A vs Model B） | 种子（局数） | 战绩 (W-L-T) | 胜率 [95% CI] | 配对净胜 VP ± SE (`t`) |
| :--- | :--- | ---: | ---: | ---: |
| `ema_1000M` [0-sim Greedy] vs `290M final.pt` [Greedy] | `20262000` (400g) | `294-105-1` | **73.6%** `[69.7, 77.5]` | **+12.97 ± 0.86** (`+15.10`) |
| `ema_1000M` [0-sim Greedy] vs `step39_gumbel` (旧 64s K4) | `20261209` (200g) | `150-49-1` | **75.2%** `[69.2, 81.3]` | **+13.67 ± 1.22** (`+11.18`) |
| `ema_1000M` [0-sim Greedy] vs `step40_gumbel` (旧 64s K4) | `20261209` (200g) | `153-46-1` | **76.8%** `[71.5, 82.0]` | **+15.80 ± 1.23** (`+12.83`) |
| **`ema_1000M_vobs` [Gumbel K=4 64/16/8]** vs `step39_gumbel` | `20262000` (400g) | `320-77-3` | **80.4%** `[76.6, 84.1]` | **+16.94 ± 0.86** (`+19.69`) |
| **`ema_1000M_vobs` [Gumbel K=4 64/16/8]** vs `step40_gumbel` | `20261209` (200g) | `165-33-2` | **83.0%** `[78.2, 87.8]` | **+17.86 ± 1.22** (`+14.69`) |
| **`ema_1000M_vobs` [Gumbel K=4 64/16/8]** vs `290M` (K4) | `20262000` (400g) | `284-116-0` | **71.0%** `[66.9, 75.1]` | **+12.11 ± 0.85** (`+14.28`) |

> **关键观察**：目前 `ema_1000M_vobs` 配上现役 `Gumbel K=4 (64/16/8, V_world@K4-det)`，相较纯网络 `0-sim Greedy` 约有 **`+3–6%` WR（`+2.1–3.3 VP`）** 增益，但明显**尚未榨干搜索潜力**（新对话的第一步基准测试就是直接测 `ema_1000M_vobs [Gumbel K=4]` vs `ema_1000M_vobs [0-sim Greedy]` 在 `seed=20261300` 上的精确基线与耗时！）。

### 3.2 现役 Gumbel K=4 MCTS 的 5 大结构性瓶颈
1. **微步碎片化（Micro-Step Horizon Collapse）**：Ark Nova 一整个“回合动作”（例如 Build 2 次、或 Play Animals 放动物 + 触发 Marine Reef 连锁奖励 + 拿图板奖励）常拆成 3–8 个子决策帧。现役 `64` sims 经过根节点分叉后，绝大多数分支仅展开到 **0.5–1.5 个己方回合**，根本看不到 2–3 回合后的 **Break 收入节奏 / 保育项目抢先手 / 对手响应**。
2. **多世界独立建树的 Strategy Fusion 与确定化高方差**：
   - `K=4` 个确定化世界各自独立跑 Gumbel 树再汇总 root Q，既存在 **Strategy Fusion**（每个世界假装对手和自己都知道完整隐藏牌堆），又因 `K=4` 抽样数太小导致高方差（若把 `K` 提到 `16–32` 而总模拟数不变，每棵树 sims 又太浅）。
   - `determinize.rs` 当前对对手手牌、终局卡做均匀随机采样，**未利用对手已打出的牌 / 留牌 / 拿牌历史做信念加权**。
3. **双估值头（`V_world` vs `V_obs`）未被联合利用**：
   - `V_world` 方差低、精度极高（`ev ≈ 0.90/0.94`），但必须依赖确定化，引入世界抽样噪音；
   - `V_obs` 零世界抽样噪音（`ECE = 1.22%`），但在具体手牌交互细节上略逊于 `V_world`；
   - 目前二者是“二选一开关”，尚未尝试 **Control-Variate 融合（以 `V_obs` 为低方差基线 + `V_world` 差分修正）** 或 **浅层 `V_obs` + 深层/残局 `V_world`**。
4. **静态死板的算力分配（`64/16/8`）**：
   - 明显一边倒的局面（如 `top1_prob > 0.92`）白白浪费 64 sims；而真正决定胜负的**开局 8 留 4 Draft、关键转折回合、Break 前一拍、保育项目抢位、终局触发时机**却只有区区 64 sims！
5. **批量 GPU 利用率低 & 残局未与 1B 网络打通**：
   - 单棵树顺序展开导致小 batch kernel launch 开销高，L4 23 GB VRAM 的吞吐远未吃满（引入 **Virtual Loss / 树内 Leaf-Batching / 根节点并行评估** 可在相同 wall-clock 下把 sims 扩 4–10×）。
   - `endgame.rs` 是早期旧模块，Ark Nova 最后 3–5 回合接近完全信息组合优化（牌堆摸牌影响衰减、终局倒计时确定），非常适合与强神经策略结合做深度 Beam/Exact 规划！

---

## 4. 推荐探索的新搜索研究方向（供新对话立项讨论）

建议新对话先花 10 分钟跑通新 L4 环境与 `Baseline 0 (Greedy)` / `Baseline 1 (现役 Gumbel K=4)`，然后从以下 5 条路线中选定优先级做严格单变量对照：

1. **方向 A — 自适应算力分配 + 关键节点深度思考（Adaptive Compute & Dynamic Budget）**：
   - 根据根节点策略熵 / Top-2 logit margin / 阶段标签（`SetupKeep` / `ActionDraft` / `Turn` / Break 前 / 终局倒计时）动态分配模拟预算（简单手 0–4 sims，关键手 256–1024 sims），在**完全相同的总平均耗时/总 NN 评估数**下冲击更高胜率。
2. **方向 B — 单树信息集搜索（SO-ISMCTS / MO-ISMCTS）+ `V_obs`/`V_world` Control-Variate 叶子估值**：
   - 把 `K` 个独立小树改为共享信息集统计量的 **Single-Observer ISMCTS**（或大 `K=16/32` 批量化 root-eval + 子节点共享），消除小 K 方差；探索 `V_leaf = α·V_obs + (1-α)·V_world` 或以 `V_obs(root)` 做控制变量降低确定化方差。
3. **方向 C — 回合级宏展开 / 复合策略压缩（Turn-Level Macro Search / Selective Sub-frame Collapsing）**：
   - 在树内部对非关键子帧（如低熵的奖励顺序、显而易见的格子摆法、forced-like `top1_prob > 0.95` 子决策）直接 greedy/fast-forward 折叠，把宝贵的模拟预算全部推向 **2–4 个完整回合之后的宏观局面**（Break 收入、项目抢位、动作卡升级顺序）。
4. **方向 D — 信念引导确定化（Belief-Weighted Determinization）与对手手牌推理**：
   - 利用对局历史（对手从展牌区拿过的公开手牌已在 `public_hand`、对手未打出的卡、对手动物园图标倾向、对手动作卡升级方向）为对手暗手牌与终局计分卡赋权重，减少“不合常理的假世界”污染搜索树。
5. **方向 E — 终局深度规划器（Endgame Horizon Solver）+ Leaf-Batched High-Sim PUCT / AlphaZero Re-search**：
   - 重构升级 `endgame.rs`（接入 `1B`/`1.7B` 策略先验与精确终局结算），当任一方接近交叉点（如 `appeal + cons*...` 距终局 ≤ 2–3 回合）切换为高宽度多步 Beam / Alpha-Beta-like 精确终局算杀；配合 GPU **Virtual-Loss Batch Expansion** 压榨 L4 算力。

---

## 5. 全新 Colab L4 实例快速启动手册（含所有已踩坑解法）

### Step 1：创建独立 Colab L4 实例（严禁复用 `arknova-l4-map0-3b`！）
调用 MCP 工具：
```json
colab:create_runtime({
  "runtimeId": "arknova-l4-search",
  "runtimeSpec": {
    "variant": "VARIANT_GPU",
    "accelerator": "L4",
    "shape": "SHAPE_STANDARD"
  }
})
```
然后调用 `colab:get_runtime({"name": "runtimes/arknova-l4-search"})` 获取 `connectionInfo.url` 与 `connectionInfo.token`（约 1 小时有效，过期前再调一次 `get_runtime` 刷新即可）。

### Step 2：通过 **Windows PowerShell** 上传源码包与冠军权重
> **踩坑警示**：**绝对不要在 WSL2 里用 curl/python 请求 `colab.dev`！** WSL2 NAT 不走 Windows localhost 代理会无限挂死；必须用 Windows PowerShell `Invoke-RestMethod` 上传！单包 < 50 MB 可直接 base64 JSON `PUT`（`arknova_rs_colab_src.tar.gz` 仅 1.8 MB，`ema_1000M_vobs.pt` 仅 34 MB，`ema_1000M.pt` 仅 48 MB，全部可单包秒传！）。

PowerShell 上传模板（在 `run_command` 中直接执行，替换 `$url` 与 `$tok`）：
```powershell
$url = "<connectionInfo.url>"
$tok = "<connectionInfo.token>"
$hdr = @{ "X-Colab-Runtime-Proxy-Token" = $tok; "Content-Type" = "application/json" }

# 1. 创建目录（逐级创建）
Invoke-RestMethod -Method Put -Uri "$url/api/contents/content/search_work" -Headers $hdr -Body '{"type":"directory"}' | Out-Null
Invoke-RestMethod -Method Put -Uri "$url/api/contents/content/search_work/ckpts" -Headers $hdr -Body '{"type":"directory"}' | Out-Null

# 2. 上传源码包 + 1B 双估值头冠军权重
function Upload-SmallFile($localPath, $remotePath) {
    $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($localPath))
    $body = @{ type = "file"; format = "base64"; content = $b64 } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Put -Uri "$url/api/contents/$remotePath" -Headers $hdr -Body $body | Out-Null
    Write-Host "[OK] Uploaded $remotePath"
}

$base = "F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research"
Upload-SmallFile "$base\colab_l4_1b_to_3b\arknova_rs_colab_src.tar.gz" "content/search_work/arknova_rs_colab_src.tar.gz"
Upload-SmallFile "$base\arknova-rs\runs\r1_m3v3_champ_1b\ema_1000M_vobs.pt" "content/search_work/ckpts/ema_1000M_vobs.pt"
# 可选：若要对标 1.7B，也可上传 ema_1700M.pt（47.6 MB）
```

### Step 3：在新 L4 上解压、安装 Rust 工具链并编译 `arknova_rs`（约 2.5 分钟）
通过 `colab:execute_code`（新建独立 session，如 `runtimes/arknova-l4-search/sessions/main`）：
```python
import os, subprocess

cmds = """
set -euo pipefail
cd /content/search_work
tar -xzf arknova_rs_colab_src.tar.gz
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
fi
source "$HOME/.cargo/env"
pip -q install maturin
export ARKNOVA_ORACLE_ROOT=/content/search_work/oracle
export ARKNOVA_RS_ROOT=/content/search_work/arknova-rs
cd /content/search_work/arknova-rs
maturin build --release -m crates/arknova-py/Cargo.toml -i /usr/bin/python3 --out /content/search_work/wheels
pip install --force-reinstall /content/search_work/wheels/arknova_rs-*.whl
# 必跑自检：确认 PyTorch 2.14 上 11/11 单元测试与 10 图导出全绿
python3 python/ppo/model_ppo.py
python3 -c "import arknova_rs; print('arknova_rs maps:', arknova_rs.all_map_names())"
"""
r = subprocess.run(["bash", "-lc", cmds], capture_output=True, text=True)
print(r.stdout[-3000:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-3000:])
    raise RuntimeError(f"Setup failed rc={r.returncode}")
```

### Step 4：首轮标准基线复现命令（新 L4 上执行，约 1–3 分钟）
在运行 `eval_ladder.py` 前务必导出环境变量：
```bash
export ARKNOVA_ORACLE_ROOT=/content/search_work/oracle
export ARKNOVA_RS_ROOT=/content/search_work/arknova-rs
export ARKNOVA_LOCK_DIR=/tmp/arknova_locks
mkdir -p /tmp/arknova_locks
cd /content/search_work/arknova-rs

# 基线 1：现役 Gumbel K=4 (64/16/8, V_world@K4-det) vs 0-sim Greedy（Dev 调参种子 20261300，N=100=200局）
python3 -u python/ppo/eval_ladder.py \
  --ckpt /content/search_work/ckpts/ema_1000M_vobs.pt \
  --rungs /content/search_work/ckpts/ema_1000M_vobs.pt \
  --deals 100 --seed-base 20261300 --device cuda --threads 10 --map-pool map0 \
  --a-sims 64 --a-build-sims 16 --a-sub-sims 8 --a-num-worlds 4 --a-leaf-mgn-w 0.15 \
  --b-sims 0 \
  --out-json /content/search_work/baseline_gumbel_k4_vworld_vs_greedy_dev.json

# 基线 2：现役 Gumbel K=4 (64/16/8, 纯 V_obs) vs 0-sim Greedy（对比 V_obs vs V_world！）
python3 -u python/ppo/eval_ladder.py \
  --ckpt /content/search_work/ckpts/ema_1000M_vobs.pt \
  --rungs /content/search_work/ckpts/ema_1000M_vobs.pt \
  --deals 100 --seed-base 20261300 --device cuda --threads 10 --map-pool map0 \
  --a-sims 64 --a-build-sims 16 --a-sub-sims 8 --a-num-worlds 4 --a-obs-value --a-leaf-mgn-w 0.15 \
  --b-sims 0 \
  --out-json /content/search_work/baseline_gumbel_k4_vobs_vs_greedy_dev.json
```
*(注：要测 10 图搜索时，只需改 `--map-pool 10maps`，且使用待会儿归档完成的 `r2_m4_10map_1b` 权重！注意修改 Rust 代码后只需在 `/content/search_work/arknova-rs` 重跑 `maturin build --release ... && pip install --force-reinstall ...` 增量重编仅需 ~15–20 秒！)*

---

## 6. 建议新对话的开局推进节奏

1. **T+0 ~ T+10 min**：按第 5 节拉起独立 `arknova-l4-search` 实例、上传 `arknova_rs_colab_src.tar.gz` + `ema_1000M_vobs.pt`、编译轮子、跑通基线 1 & 基线 2（顺手记录精确的 `ms/decision`、NN forward 次数、WR 和 VP 净胜）。
2. **T+10 ~ T+25 min**：精读 `crates/arknova-search/src/{gumbel.rs, buckets.rs, endgame.rs, eval_match.rs}` 与 `crates/arknova-core/src/determinize.rs`，结合基线对局日志做**误差归因分析**（到底输在信息集方差、微步视野太短、算力浪费还是残局误算？）。
3. **严格迭代闭环**：
   - 每个新搜索想法只做**单变量对照**，先在 **Dev 种子 `20261300`（`N=100=200g`）** 与 **现役 Gumbel K=4（同耗时预算！）** 直接对抗；
   - 任何新搜索算法必须先跑过 **6-Zone Zero-Leak 单元测试** 与 **Rust `cargo test` + `clippy -D warnings`**；
   - 确认在 Dev 上显著打败现役 Gumbel K=4 后，再用神圣留出种子 **`20261209`（200g）+ `20262000`（400g）** 一次性最终验收，并把实验代码/结果同步回本地独立目录 `research/arknova-search-exp/`（不触碰原对话目录）。
