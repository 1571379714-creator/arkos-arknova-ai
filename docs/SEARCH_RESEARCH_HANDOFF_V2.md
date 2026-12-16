# Ark Nova AI — 搜索研究与 Sprint 4 交接文档（v2，供新对话直接续接）

> **交接生成时间**：`2026-12-12 18:35 (+08:00)`  
> **前序对话**：已完成 Stage 1–7（`MacroSearch v3 → v4.1 Gen4_Titan → v5.1` 跨 `map0 1700M/2000M` 与 `10maps 1650M` 全谱系验证）。  
> **已锁定最终决策**：**正式保留 `v4.1 (Gen4_Titan)` 作为主力搜索基线**；**完整归档 `v5.1` 至 `archive/v5/`**；**保留 Sprint 4（无偏模式脱盲微调 + ExIt 搜索蒸馏）作为下一阶段核心探索路线**。  
> **开局原则**：请新 Agent 先通读第 1 节隔离红线，并按第 6 节向用户确认启动优先级后再执行任何写操作或启动算力任务。

---

## 1. 最高优先级：跨对话资源与文件绝对隔离红线

主线训练对话可能正在并行运行长程训练，请**严格遵守以下边界，绝对禁止触碰**：

| 资源 / 路径 | 占用状态 | 新对话权限与铁律 |
| :--- | :--- | :--- |
| **本地 GPU（RX 9070, 15.8 GB）** | 主线训练独占 | **严禁使用本地 GPU**！所有推理、搜索、微调与评测均在独立 Colab L4 实例上运行（除非用户显式确认本地空闲并授权）。 |
| **主线 Colab 实例** `runtimes/arknova-l4-map0-3b-r2`（及任何含 `map0-3b` 字样实例） | **主线训练独占** | **绝对禁止触碰**（严禁 `execute_code` / `delete_runtime` / 上传或覆盖文件）。 |
| **原搜索实验 Colab 实例** `runtimes/arknova-l4-search-10m` | 截至 `2026-12-12 18:30` 仍处于**空闲在线状态**（环境已配齐 Rust 1.100.1 + clippy + maturin + `e81db8c` + `ema_1650M_vobs.pt` + `ema_2000M.pt`） | 开局先调 `colab:list_runtimes` 核查：若仍在线且用户同意，可直接复用（或先释放后新建独立实例，如 `arknova-l4-sprint4`）。 |
| **WSL 主仓库** `/root/arknova-rs` | 主线训练使用中 | **只读不写**！严禁修改源码或运行 `maturin develop` 覆盖其 `arknova_rs.so`。 |
| **本地训练目录** `research/arknova-rs/` 与 `F:\ark nova ai\research\arknova-rs\` | 主线镜像与权重产出目录 | **严格只读**（可读取权重上传至独立 Colab L4）。所有搜索/Sprint 4 代码、权重副本、实验数据与报告一律写入独立隔离目录：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-search-exp\`。 |
| **冻结 Python Oracle** `research/python-marine-draft-20261114/` | 权威规则真值源 | **永久只读冻结**，严禁任何修改。 |
| **端口 `8787`、`18793`、本地 Google Drive 同步盘、远端 `git push`** | 系统与安全红线 | **绝对禁止触碰与推送**。Colab 文件传输一律通过 Windows PowerShell `Invoke-RestMethod` / `Invoke-WebRequest` + `X-Colab-Runtime-Proxy-Token` 直传（严禁在 WSL2 中请求 `colab.dev`）。 |

### 六条工程与评测铁律
1. **Zero-Leak 零泄露生命线**：`V_world` 只能在 `determinize()` 采样后的想象世界中调用；任何搜索改动必须通过 **6 隐藏区 × 4 阶段 0-bit Zero-Leak Rust 单测**（`cargo test --workspace --release` 全绿）及 `cargo clippy -p arknova-core -p arknova-search --all-targets -- -D warnings` **0 警告**。
2. **Engine Parity**：规则或确定化变动必须与冻结 Oracle 保持 0-diff Parity。
3. **种子严格隔离**：
   - **Dev 调参/消融种子**：`20261300`、`20263000+`。
   - **Sacred Holdout 一次性终验种子（严禁用于调参/选超参）**：`20261209`（主门禁）、`20262000`（大样本复核）。
4. **评测样本量规则**：快速筛选可按 `n_deals=13`（`26g` 配对局）起步；若胜率与净胜分均未显著（`p_wr >= 0.05` 且 `p_vp >= 0.05`），自动扩至 `n_deals=25`（`50g`）；最终留出验收建议 `50g–200g`。
5. **指标透明**：每次对照必报 `WR [95% CI]`、`配对 VP ± SE (t, p)`、`fail=0 / trunc=0`、`s/局`、`ms/dec`、`NN/dec`，以及 6 项策略多样性遥测（`Enc5/Anim5`, `Worker2%`, `SponII%`, `ProjTiers(L/M/H)`, `1stProjBrk`, `<=2R%`）。
6. **无偏奖励铁律**：Sprint 4 训练/微调**绝不加入人工偏置奖励**，仅允许纯胜负 + 净胜分奖励与退火式采样探索课程。

---

## 2. 上一轮研究核心成果与经验教训（切勿重复踩坑！）

### 2.1 正式保留主力：`MacroSearch v4.1 (Gen4_Titan)`
- **核心架构**：`Turn` 级复合宏展开（`CompoundMacro B=3`）+ 2-Ply 对手反制 MIN + 3-Ply 己方接续 MAX + 固定视野 `H=16` 与中点 `TD(t=8, w=0.45)` + **3 阶段 Paired-CRN Student-t 统计赛跑（`K = 24 → 64 → 128`, `t < 2.2 / t < 1.9`, 开局/残局 `48 → 88 → 152`）** + 决赛 `root_idx` 去重 + 残局噪声帧剪枝 + `Turn` 专属高杠杆门控（`turn_skip_p1_thresh = 0.988`）。
- **已验证最高留出成绩（Sacred Holdout `20261209`, `map0`, `200g`, `fail=0, trunc=0`）**：
  - `2000M Gen4_Titan` vs `2000M Greedy`：**`173W-26L-1T = 86.8% WR` `[82.4%, 91.1%]`**，**`+18.75 ± 1.05 VP`（`t=+17.85`, 约 `+327 Elo`）**，`13.84s/g`，`7,520 NN/dec`。
  - `2000M Gen4_Titan` vs `1700M Gen3_Apex`：**`114W-84L-2T = 57.5% WR` (`p=0.0265`)**，**`+3.17 ± 1.15 VP` (`t=+2.77, p=0.0057`)**。
- **跨模型即插即用**：因 Student-t 统计量天然尺度不变，可直接无调参套用到更新的 `v18` `map0 3B` 或 `10maps 3B` 权重上。

### 2.2 已归档实验：`MacroSearch v5.1`（Stage 6 10 图 `1650M` + Stage 7 `map0 2000M`）
全部 6 个模块（`M1A_Rescue`, `M1B_Commit`, `M2A_BreakHorizon`, `M2B_BreakBeam`, `M3_ValueEnsemble`, `M4_EndgameSolver`, `M5_PlanPersist`）已完成逐项筛选 + 联动矩阵 + 100g 跨独立种子确认 + 跨模型复验，核心结论：

| 发现类别 | 核心数据证据 | 对后续研究的指导意义 |
| :--- | :--- | :--- |
| **1. 中算力档显著增效（已验证、已归档备用）** | `M2B_BreakBeam + M5_PlanPersist` (`Gen5_BreakFast`)：<br>• `10maps 1650M` vs `Ctrl_10m` (100g 跨种子)：**`61.5% WR / +4.65 ± 1.77 VP (p=0.0086)`**，仅增 `+1.5%` 算力<br>• `map0 2000M` vs `MacroPro` (50g)：**`53.0% WR / +3.58 ± 1.40 VP (p=0.0104)`** | 若 Sprint 4B 需要低成本高速教师（`6–12s/局`）批量采集 ExIt 蒸馏数据，可直接从 `archive/v5/` 复用 `Gen5_BreakFast`！ |
| **2. 重算力档纯推理已触顶** | `Gen5` 对阵顶配 `Gen4_Titan`：<br>• `10maps 1650M` (`20261209`, 50g)：`53.0% / -1.40 ± 2.01 VP`<br>• `map0 2000M` (`20261300`, 3 变体合计 150g)：`77W-72L-1T = 51.7% / -0.23 VP`<br>• 注：高算力下硬 `SubCommit` 会跳过 320+ 次高精子帧搜索（关掉后 VP 拉回 `+2.08` 至 `+0.74 VP`，对 Greedy 留出 `86.0% / +19.78 ± 2.19 VP`） | **`v4.1 (Gen4_Titan)` 已吃尽静态 `Policy + V_world` 的纯推理天花板**；不要再花时间堆叠浅层推理启发式，应保留简洁的 `v4.1`，把算力投入 Sprint 4 或真正正交的信念/对手建模突破！ |
| **3. 障碍 C（`V_world` OOD 惩罚）因果铁证** | 无 `V_world` 对照 `Diag_OOD_H99_Rescue`（`term_leaves=100%`, 26g）：<br>• **`SponII`：`0.0% → 23.1%`**<br>• **`Worker2`：`0.0% → 14.8% (4/27)`**<br>• **`Enc5`：`0.00 → 0.19/g`**<br>启用 `V_world` 下仅 `FullStack` 解锁 `Worker2=9.9%, SponII=2.0%` (`53.0%`) | 彻底学会 `Sponsors II`、`二盾开人`、`5 格大动物` 等人类高阶路线**必须通过 Sprint 4A 训练端模式脱盲**抹平 `V_world` OOD 惩罚；`FullStack` 可作离线冷门轨迹采集器。 |
| **4. 已证伪死胡同（切勿重跑）** | • `M2A_BreakHorizon`（休息截断视野）：`1 Break` `-2.14 VP`、`2 Breaks` `-3.78 VP`（视野长度偏置）<br>• `H=20` 双点 TD 锚：`-8.2% WR`（末段摸牌方差反噬）<br>• 子帧过宽分支（`opp_sub_fork + me_sub_fork + B=4`）：`-1.5% WR`（赢家诅咒） | 固定视野 `H=16 + TD8(0.45)` + `B=3` 已是锐利最优峰；休息规划只宜作候选提议（`M2B`），绝不可作估值截断（`M2A`）。 |

---

## 3. 本地资产与可用权重清单

### 3.1 搜索研究独立归档根目录
`<EXP>` = `F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-search-exp`

| 路径（相对 `<EXP>`） | 状态 / 用途 |
| :--- | :--- |
| **`README_STATUS.md`** | 资产状态总索引 |
| **`SEARCH_RESEARCH_REPORT.md`** | Stage 1–7 完整实证研究报告（所有表格与遥测） |
| **`roadmap\SPRINT4_FUTURE_ROADMAP.md`** | **Sprint 4 详细执行路线图**（Route A 脱盲微调 + Route B ExIt 蒸馏） |
| **`NEXT_GEN_SEARCH_MASTER_PLAN.md`** | 原始总体架构计划书（含 6 项策略多样性审计规格） |
| **`export_v41\`** & **`arknova_search_exp_bundle_v41.tar.gz`** | **【正式保留主力】`MacroSearch v4.1 (Gen4_Titan)` 完整源码、单测与 Stage 1–5 数据** |
| **`archive\v5\`**（含 `ARCHIVE_NOTE.md`、`export_v51\`、`arknova_search_exp_bundle_v51_10map_and_2000m.tar.gz`） | **【已归档】`MacroSearch v5.1` 全套源码与 Stage 6/7 全部 28 份数据**（SHA256 `4de2ab3beb7f7125497f8f878aa417af10128e89a9e53ab47796ef619389c3e2`） |
| **`ema_1650M_vobs.pt`**（63.2 MB） | `10maps` M4 1650M 零漂移双头权重（`fit_vobs.py --map-pool 10maps` 已拟合，SHA256 `44baa0e6fcd9db2cd93e841a76cf44145cd1c74cbdcb123c35650a8ecc24b925`） |
| **`ema_1700M_vobs.pt`**（34.0 MB） | `map0` 1700M 零漂移双头权重 |

### 3.2 只读基座源码与最新模型权重（开局可先检查是否有更新的 `2B/3B` ckpt！）
- **10 图最新基础源码包**（commit `e81db8c`，含 10 图 Rust 引擎与自动 `fixed_board_id=None`）：
  - `F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\colab_l4_1b_to_3b\arknova_rs_colab_src.tar.gz`（注：请确认时间戳/commit 是否已是最新 `e81db8c` 或更新）
- **10 图 M4 权重目录**（`10.91M` 参数，`2L-3hop MixHop + 128d set_film + 640x3`，`fixed_board_id=None`）：
  - `F:\ark nova ai\research\arknova-rs\runs\r2_m4_10map_3b\`（已知 `ema_1650M.pt` SHA256 `f110c11f78c74c64c09d2b57252f9e11c520181dc2434e9c915b3495404735bc`；开局先 `ls` 查看是否已产出更新的 `ema_2000M+ / 3000M`！）
- **单图 `map0` 3B 权重目录**（`5.99M` 参数，`M3v3`，`v18`）：
  - `F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-rs\runs\r1_m3v3_champ_3b_colab\`（已知 `ema_2000M.pt` SHA256 `ffdd0501a8ce1f069bf0c7980e795a347e1b32ec18a6dc38e6e841fd688c3484`；开局先 `ls` 查看是否已产出 `2500M / 3000M`！）

---

## 4. 新对话两大核心研发路线

### 主攻线 1：Sprint 4 — 模式脱盲微调与 ExIt 搜索蒸馏飞轮（预期最高收益：`+50 ~ +150 Elo`）
详尽方案见 `<EXP>\roadmap\SPRINT4_FUTURE_ROADMAP.md`，核心分两条可独立或串联推进的支线：

1. **Sprint 4A：无偏奖励模式脱盲微调（Mode-Unblinding Fine-Tuning）**
   - **目标**：彻底击穿 **障碍 C（`V_world` OOD 惩罚）**，让模型在纯真实胜负驱动下自然掌握人类顶级冷门流派（`Sponsors II`、`二盾开人 Worker2`、`5 格大笼/大动物`）。
   - **核心设计**：
     - 在独立 Colab L4 上拉取最新强基座权重的**只读副本**做 **50M–150M 步轻量续训**；
     - **0 人工塑造奖励**（100% 纯胜负 + 净胜分奖励）；
     - 前 80% 步数在 Rust/Python 采样端施加轻量强制探索课程（约 `15–20%` 对局强制探索 `Sponsors II`、`15%` 强制探索 `2nd Worker`、手牌含 5 格大动物时 `20%` 探索 `Enc5`），让 `Policy` 学会配合动作、`V_world` 获得真实终局胜负标签；
     - 后 20% 步数（~20M–30M 步）**彻底关闭全部探索约束自然退火**；
     - **验收门禁**：退火后保持合理非零策略多样性（如 `SponII 5%–20%`, `Worker2 5%–15%`），且在神圣留出集 `20261209` 上**纯 Greedy** 与 **叠加 `v4.1 Gen4_Titan`** 均显著胜过原基座！
2. **Sprint 4B：搜索蒸馏飞轮（ExIt Distillation）**
   - **目标**：把 `v4.1 MacroPro / Gen4_Titan` 相对 `Greedy` 的 `+280 ~ +350 Elo` 优势蒸馏回网络内部，使基座本身和搜索内部 Rollout 同步升档。
   - **核心设计**：
     - 用高吞吐教师（`v4.1 MacroPro` 或归档 `v5.1 Gen5_BreakFast`，`6–12s/局`；可选混入 `10–20%` `FullStack` 冷门轨迹）生成高置信搜索根策略分布；
     - 在基座副本上执行轻量 KL / CE 策略蒸馏（配小 KL 锚定防遗忘）+ `fit_vobs.py` 重校准双头；
     - **验收门禁**：验证“**蒸馏新基座 + `v4.1 Gen4_Titan`**”在 `20261209` 上显著击败“**原基座 + `v4.1 Gen4_Titan`**”！

### 主攻线 2：超越 `v4.1` 天花板的真正正交搜索新方向
若用户同时希望探索纯搜索层面的突破（区别于已被证明在 `K=128` 下饱和的 `v5.1`），建议聚焦以下 3 个尚未触碰的正交维度：
1. **跨决策全局自适应算力分配（Global Adaptive Budget）**：将 `Gen4_Titan` 在低收益平庸帧上的算力彻底回收，集中投入高杠杆节点（开局 Draft / 关键 Break 前 / 保育项目抢位 / 终局临界回合），在同平均耗时下做更高方差提纯。
2. **信息集信念与非 Greedy 对手建模（History-Based Belief Determinization & Opponent Modeling）**：利用对手已打牌、从展示区拿牌、升级路径与动物园图标分布对确定化世界加权（减少假世界污染），并探索对抗更强搜索对手的深度博弈响应。
3. **新 3B 强权重 / Sprint 4 新权重上的 `v4.1 Gen4_Titan` 扩展律重标定**：检验基座进化后 `H`、`TD` 锚点、`turn_skip_p1_thresh` 与 `K` 赛跑门槛是否发生迁移。

---

## 5. 环境启动与历史已踩坑避雷清单

### 5.1 Colab L4 环境速查
- 若 `runtimes/arknova-l4-search-10m` 仍在线，其 `/content/search_work/` 下已就绪：
  - Rust `1.100.1` + `clippy` + `maturin 1.16.0`
  - `/content/search_work/oracle/`（只读冻结 Oracle）
  - `/content/search_work/arknova-rs/`（当前编译装的是 `v5.1`，**若要恢复纯净 `v4.1` 代码，只需把 `<EXP>\export_v41\src\macro_search.rs` 等文件覆写回 `/content/search_work/arknova-rs/crates/` 并增量重编 ~15 秒即可**！）
  - `/content/search_work/ckpts/`（已有 `ema_1650M.pt`, `ema_1650M_vobs.pt`, `ema_1000M_10map.pt`, `ema_2000M.pt`）
- 若需新建全新 L4 实例，参考原 `SEARCH_RESEARCH_HANDOFF.md` 第 5 节，并在编译前安装 `rustup component add clippy`。

### 5.2 六个高频踩坑避雷（血泪总结）
1. **10 图评测必须转换 `map_pool` 并清空 `fixed_board_id`**：Rust `MacroH2HRunner` 要求 `parse_map_pool_arg("10maps")` 转为 `Vec<String>`；且非 `map0` 时必须把所有加载模型的 `mdl.fixed_board_id = None`（`map0` 时保留原值，如 `ema_2000M.pt` 的 `26`）！参考 `export_v51/run_macro_bench.py` 第 43–51 行。
2. **Rust 单元测试环境变量**：跑 `cargo test --workspace --release` 必须设置 `ARKNOVA_ORACLE_ROOT=/content/search_work/oracle`。
3. **长任务防 600s 超时**：Colab `execute_code` 600s 会 `DEADLINE_EXCEEDED`。超过 8 分钟的评测/训练任务一律用 `nohup python3 -u ... > log 2>&1 < /dev/null & echo $!` 放后台，配合 `schedule` 工具定时唤醒检查（**严禁轮询死循环或 shell sleep**）。
4. **PowerShell 文件直传**：严禁在 WSL2 中请求 `colab.dev`；超过 50 MB 的权重（如 `ema_1650M.pt` 86 MB）必须按 20 MB 分块走 `chunk: 1, 2, ..., -1` 的 base64 JSON `PUT`（详见 `colab:get_runtime` 文档）。
5. **自动扩样 p 值键名**：`run_macro_bench.py` 中 `_summarize_paired` 返回键名为 `p_wr` 与 `p_vp`。
6. **`turns_taken` 语义**：同一回合内从 `Frame::Turn` 进入子帧（如 `ActBuild`/`ActAnimals`）时 `turns_taken` **不递增**；任何跨帧状态绑定必须考虑 `cur_turn == saved_turn || cur_turn == saved_turn + 1`。

---

## 6. 给新对话 Agent 的首轮开局动作

进入新对话后，请先：
1. 调用 `colab:list_runtimes` 检查 `arknova-l4-search-10m` 状态（绝不触碰 `arknova-l4-map0-3b-r2`），并只读检查本地 `r2_m4_10map_3b\` 与 `r1_m3v3_champ_3b_colab\` 是否有更新的 `2B/3B` 权重产出；
2. 简要向用户确认以下 3 项后即刻开工：
   - **优先推进哪一条主线？**（A. Sprint 4A 无偏模式脱盲微调；B. Sprint 4B ExIt 搜索蒸馏；C. 新搜索正交方向如全局自适应算力/历史信念确定化）
   - **首选哪个基座权重与图池？**（例如最新 `10maps` 权重还是 `map0` 最新权重？）
   - **Colab 实例处理**：复用现有 `arknova-l4-search-10m`（若在线），还是新建全新实例并释放旧实例？
