# Ark Nova AI 搜索侧与“训练–搜索协同全流程”优化交接文档（V3 · 配套共享 A100 版）

> **交接时间**：`2026-12-13 19:45 (UTC+8)`  
> **定位说明**：本文档与训练对话刚生成的 [SHARED_A100_PIPELINE_OPT_HANDOFF.md](file:///f:/ark%20nova%20ai/SHARED_A100_PIPELINE_OPT_HANDOFF.md) **严格互补配对**，请新对话**同时完整阅读两份交接文档**后统筹立项。  
> - **共享 A100 接入、硬隔离红线（`opt-pipeline` Session、绕开 `gpu_lock.py`、`≤6` 线程、`≤28–30 GiB` VRAM、`2026-12-14 02:00` 备份大限）与训练底座清单**，完全遵循 [SHARED_A100_PIPELINE_OPT_HANDOFF.md](file:///f:/ark%20nova%20ai/SHARED_A100_PIPELINE_OPT_HANDOFF.md) 第一至三章，本文不重复赘述。  
> - 本文重点交付：**（1）搜索侧全量资产与 `MacroSearch v4.1` 接入方法；（2）Stage 1–8（含刚结项的 Sprint 4A/4B）完整实证与严禁重踩的搜索/蒸馏死胡同；（3）容易混淆的 Zero-Leak 规则精确澄清；（4）结合 A100 算力与训练流水线的“训练–搜索协同”最高 ROI 突破路线。**

---

## 一、搜索侧核心资产地图（重要：`v4.1` 尚未合入主仓库！）

> **⚠️ 关键工程提示**：共享 A100 上的 `/content/arknova-rs`（commit `c218094`）仅包含早期 `GumbelBatchPool`，**尚未包含搜索主线冠军 `MacroSearch v4.1 (Gen4_Titan)`**！新对话在独立副本 `/content/research_opt` 中做搜索或训练–搜索闭环时，请从以下独立归档目录合入 `v4.1` 源码（严禁覆盖全局 site-packages，用 `pip install --no-deps --target /content/research_opt/pylibs` 隔离安装）。

独立隔离归档根：
`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\arknova-search-exp\`

| 资产 / 文件 | 状态 | 核心内容与用途 |
| :--- | :---: | :--- |
| `export_v41/` 及 `arknova_search_exp_bundle_v41.tar.gz` (82 KB) | **Active Champion（主力搜索基线）** | **`MacroSearch v4.1 (Gen4_Titan)`** 完整 Rust 源码（`macro_search.rs`, `search_bindings.rs`）、6-zone×4-phase Zero-Leak 单测与 `run_macro_bench.py`。尺度不变，原生兼容所有 `v18` 单图/10 图权重（含 `M3v3` 与 `M4`）。 |
| `archive/v5/export_v51/` 及 `arknova_search_exp_bundle_v51_10map_and_2000m.tar.gz` | **Archived（中算力教师参考）** | **`MacroSearch v5.1`**（`M1`–`M5`：`SubCommit / BreakBeam / ExactEG`）。高算力档与 `v4.1` 持平故归档，但**中算力档 `Gen5_BreakFast`（`M2B+M5`, `~1,950 NN/dec`）在 `10maps 1650M` 与 `map0 2000M` 上均显著超越同算力 `MacroPro` `+3.58 ~ +4.65 VP`**——若构建低成本 ExIt 搜索数据采集器，可参考复用其 `BreakBeam` 思路。 |
| `sprint4/SPRINT4_EXPERIMENT_REPORT.md` | **最新结项详报** | Stage 8（Sprint 4A + 4B）在 `map0 3B` 上超过 50 组受控实验的完整数据账本与法医结论。 |
| `SEARCH_RESEARCH_REPORT.md` & `README_STATUS.md` | **Stage 1–8 全量总览** | 涵盖 Phase 0 诊断、Stage 1–5（`map0 1700M/2000M`）、Stage 6（`10maps 1650M`）、Stage 7（`map0 2000M`）与 Stage 8（`map0 3B`）。 |

---

## 二、当前搜索冠军基线与关键定量标杆

### 2.1 `MacroSearch v4.1 (Gen4_Titan)` 核心架构
- **3 阶段 Paired-CRN Student-t 统计赛跑（`K=24 → 64 → 128`）**：公共信息合法 Determinization 多世界并行推演 + 候选去重 + 回合复合宏动作（`expand_turn_macros=3`）+ 2-Ply 对手反制 MIN（`opp_minimax_w=0.7`）+ 3-Ply 己方接续 MAX（`me_max_w=0.75`）+ `H=16` 视野叠加中段 `TD(t=8, w=0.45)` 轨迹价值 + 残局噪声帧剪枝 + `Turn` 高杠杆门控。
- **标杆战绩（均满足 `fail=0, trunc=0`）**：
  - `map0 2000M` 神圣留出 `20261209` (200g)：**`86.8% WR [82.4%, 91.1%]` / `+18.75 ± 1.05 VP`** vs `2000M Greedy`（`7,520 NN/dec`）。
  - `10maps 1650M` 神圣留出 `20261209` (50g)：**`76.9% WR` / `+14.37 VP`** vs `1650M Greedy`；中算力 `Gen5_BreakFast` vs `MacroPro` **`+4.65 VP (p=0.015)`**。
  - `map0 3000M` Dev `20261300` (26g)：`MacroPro (K=12, verify=0)` vs `3000M Greedy` **`69.2% WR [55.5%, 83.0%] (p=0.0062)` / `+7.50 ± 5.04 VP`**（`1,739 NN/dec`, 改步率 `29.8%`）。
  - **重要空缺（立即可测！）**：**`M4 10.9M 10maps 3B`（`/ema_3000M.pt` 已在 A100 磁盘）及 `r6_m4_spec_*` 尚未跑过 `v4.1 Gen4_Titan` 摸底！** 在 A100 上 `Gen4_Titan` 速度预计比 L4 快 `2.5×–3.5×`。

### 2.2 ⚠️ Zero-Leak 与 `V_world` vs `V_obs` 的精确边界（务必厘清！）
> 请特别注意将训练交接文档 §3.6 中的 `V_obs` 原则与多世界 Determinization 搜素正确对齐，避免误伤 `+3.4 VP` 的合法搜索增益：
1. **严禁对真实对局状态使用 `V_world`**：在任何真实根节点、未重采样状态或外部对弈接口中，直接评估状态必须严格使用 **`V_obs`（`v_obs_priv_leak == 0.0`）**。
2. **合法 Determinization 世界内部可使用 `V_world`（100% Zero-Leak）**：在 `MacroSearch v4.1` 的每个想象世界 $w \in \{1..K\}$ 中，所有 6 类隐藏区（对手手牌、对手终局卡、主牌库顺序、弃牌堆暗信息、展示区后续牌等）均先经 `determinize_public_state` **严格仅用公开信息重新随机化**（已由 Rust 6-zone×4-phase 0-bit 泄露单测强制锁死）。此时世界 $w$ 内的暗牌完全是搜索器自己生成的假设采样，不含 1 bit 真实暗信息，因此在世界 $w$ 的 `16-ply` 叶子节点用 `V_world` 评估该假设世界是 **100% 合法 Zero-Leak**，且在 Stage 1B vs 1C 同条件对比中显著强于叶子用 `V_obs`（`+9.38 VP` vs `+5.99 VP`, **`+3.39 VP`**）。
3. **两条均值得优化**：
   - 在线同步蒸馏更强的 `V_obs`（提升根节点剪枝、无重采样快估与信念权重）；
   - 同时优化 `V_world` 的**叶子相对排序质量**（直接决定 Determinization 搜索上限）。

---

## 三、搜索与 Sprint 4（Stage 6–8）血泪踩坑清单（严禁重踩！）

结合训练交接文档第三章的 8 条红线，以下 **6 条搜索与训练–搜索闭环实证死胡同** 同样已被 80+ 组严格实验证伪，**严禁重复浪费 A100 算力**：

1. **严禁在静态权重上继续堆砌复杂推理期搜索启发式（Stage 6–7 已证伪天花板）**
   - `v5.1`（`SubCommit + BreakBeam + ExactEG`）在 `10maps 1650M` 与 `map0 2000M` 两个模型上复现出完全一致的结果：重算力档对 `v4.1 Gen4_Titan` 合计 150 局仅 **`51.7% WR / -0.23 VP`**；且硬 `SubCommit` 锁定历史子计划反致均分下降 `-1.34 ~ -1.40 VP`。静态 `Policy + V_world` 的纯推理红利已被 `v4.1` 吃尽，真正突破必须来自 **神经网络本身 + 训练–搜索协同**。
2. **严禁对已高度收敛的单图 3B 模型做单节点强制探索“模式脱盲”（Sprint 4A 证伪）**
   - 在 `map0 3B` 上强制探索 `Sponsors II / Worker2 / Size-5` 训练 `43.65M` 步后证明：真值回报（`-0.858 / -0.627 / -0.300`）反而比 `BASE V_world` 预测（`-0.598 / -0.166 / -0.236`）**更差**；9 路替换消融中替换任意一张标准升级均掉 `-8.65 ~ -28.62 VP`，解除掩码后瞬间归零。
   - **对比启示**：训练文档中的方向 B（`r4_m3v3_spon2_unlock`）从 0 步起步解锁 `Sponsors II` 在 286M 时仅差 `-1.24 VP`——说明**多流派/条件化升级必须在训练早中期（或跨多图多生态 League）培养，绝不能在 3B 单图收敛末期硬掰单节点**。
3. **严禁在 ExIt 策略蒸馏中对搜索改步做高倍上采样加权（Sprint 4B Batch 1–2 证伪）**
   - 对高置信改步加权 `4x–8x` 会严重扭曲贝叶斯基率（在搜索 85% 认同 Greedy 的状态簇也强行翻转），导致 `val_ent` 暴涨（`0.53 → 0.83`）、确认步保持率崩跌（`99.8% → 91.4%`）、held-out `val_dq_gain` 掉为负数（`-0.00032`）。
   - **正确做法**：搜索蒸馏必须采用**无基率扭曲的目标**（`w=1.0` 无偏 `Direct-EV` / 无权 `PureBC` / 无权 `Q-Softmax`），且必须同时监控 held-out **`val_dq_gain`（净搜索 Q 增益）** 与确认步保持率 `val_cf`。
4. **严禁盲目对全部帧做小规模（800g）离线搜索蒸馏，尤其不可在已饱和 `map0 3B` (6M) 上硬压（Sprint 4B 18 组消融证伪）**
   - 800 局双方搜索（`120,594` 行）的分帧诊断证明：**`act_build / discard_hand / take_card / cons_tile` 改步在千局规模下全为负迁移（破坏 1500 万局积累的选格/选牌直觉）**；仅 **`turn (140)`**（教网络多打 `+63%` X-token、少打裸 `Cards`）在严锁非目标帧后取得真实正增益 `val_dq = +0.00287 (+66/-46)`，但 `184g → 736g` 缩放饱和在 Oracle 的 `~7.7%`，证实 **`6M` 参数网络在 `map0 3B` 上超过 92% 的搜索优势属 16-ply 实例前瞻，无法靠小数据离线蒸馏压缩**。
5. **严禁把全局边缘 `V_world` MSE 下降等同于搜索对弈胜率提升（Sprint 4B `Vsharp28k` 留出反转教训！）**
   - `ema_3000M` 的 `V_world` 在零熵锐利局中局核心区（`|V| ∈ [0.2, 0.8]`）存在 `+11%–15%` 欠自信。用 `28,000` 局纯 Greedy 锐利局 + `800` 局搜索局做 MC 终局回归（策略 0 漂移）后，在全部 800 局未见搜索局上将 `out_mse` 砍掉 `-0.00701`、`mgn_mse` 砍掉 `-0.01110`、`corr` 涨 `+0.0042`、中局斜率修回 `1.00`，Dev `MacroPro` 也连胜 `54% / 55%`；
   - **但在神圣 Holdout `20261209` Gate 1（50g `Gen4_Titan` vs `Gen4_Titan`）上反跌至 `22W-27L-1T = 45.0% (-2.96 ± 2.56 VP, p=0.3865)`！**
   - **深层根因**：`MSE(V, ±1)` 虽修好了边缘校准，却使 `|V| ≥ 0.8` 饱和态激增 **`+25%`**（压扁 `clamp(-1,1)` 后的叶子比较梯度），且 `28k` 局 MC 目标在**同根兄弟分支相对排序 `V(s_a) - V(s_b)`** 上反而不如原 1500 万局 GAE `V_world` 细腻！
6. **严禁小并发跑 `MacroH2HRunner` 且切记 60M 小步 PPO 退火的幂律极限**
   - `n_deals=13`（26g）时 GPU 利用率仅 14%（单局慢 4×），评测与采数务必 `n_deals ≥ 25–100` 高并发攒大 batch；
   - 在 `3B` 饱和基座上跑 `60M` 低熵 PPO 退火（`r4b_cooldown_v1`）仅得 `51.0% (+0.15 ± 0.74 VP)`，精准贴合 `2B→3B` 幂律斜率（`+0.22 VP / 60M`）。

---

## 四、给新对话的“训练 + 搜索全流程协同”高 ROI 突破路线图

综合两份交接文档，新对话坐拥 **A100 40GB（37.5 GiB 空闲显存 + 强大 bf16 算力，但剩余约 8 小时强回收窗口）**，建议跳过所有已被证伪的“单图 3B 末期小步微调”与“静态推理启发式”，直击以下 **4 个真正有代际跃升潜力的全流程方向**：

### 路线 A（工程底层倍增器，1–2 小时可见效）：异步流水线 + 吞吐/样本效率重构
- **切入点**（呼应训练交接文档方向 2）：A100 上当前 `M4` 训练 `roll(1.60s)` 与 `trn(1.28s)` **严格串行**、GPU 仅用 45%（84W/400W），且 `epochs=1` 看完即丢。
- **可落实验证**：
  1. Profiling 拆解 `roll=1.60s`（Rust 步进 vs PyTorch 前向 vs D2H/H2D 拷贝），引入 **1-step Async Rollout/Learner Overlap（带 V-trace / PPO clipping）** 与 **CUDA Graph / 融合张量打包**，在限制 `≤6` CPU 线程下力争把吞吐推高 `+40%–70%`。
  2. 对比 **KL 自适应多 Epoch / Value-Head 独立多步回放** + **训练期同步在线蒸馏 `V_obs`（`stop_grad` 共享特征 + 实时从 `V_world` & 回报蒸馏）**，直接把样本效率（达到同等 Dev ELO 所需决策数）压缩 `1.5×–2.5×` 并消除后置 `fit_vobs` 的 `2.6M` 样本瓶颈。

### 路线 B（搜索→价值头协同核心突破）：成对兄弟排序价值头 + HL-Gauss 分布价值
- **直击 Sprint 4B `Vsharp28k` 教训**：搜索真正需要的不是全局 `MSE(V, ±1)` 边缘校准，而是**同根不同候选展开叶子的相对排序精度 `P(Q(s, a_1) > Q(s, a_2))`** 与 **低尾部饱和误差**！
- **具体方案**：
  1. 在神经网络中把标量 MSE 价值头升级为 **HL-Gauss / Two-Hot 分布价值头**（`model_ppo.py` 已有 `hl_gauss` 框架！），先做 100M–200M 短跑同算力 A/B 验证其对 Greedy 与搜索叶子的双重增益；
  2. **成对兄弟排序微调（Pairwise Sibling-Ranking Value Loss）**：利用 `MacroSearch` 展开的 Paired-CRN 候选对 `(s_best, s_runnerup)`（已有去重逻辑！），用 `L = BCE((V(leaf_best) - V(leaf_runner)) / τ) + λ * L_anchor` 直接优化兄弟叶子排序，彻底避免 `|V| ≥ 0.8` 饱和副作用！

### 路线 C（架构升级 + 训练期轻量搜索反哺，突破 `6M/10.9M` 表达天花板）
- **呼应训练交接文档方向 1 & 4 + Sprint 4B 帧可学性发现**：
  1. **架构升级（`M5` 原型）**：在 A100 40GB 上几乎零延迟地把 `SetFiLM` 升级为 **Card ↔ Board ↔ Project ↔ Action-Order 联合 Cross-Attention Transformer**，增加 **Option-Aware 交互头**，用 `100M–200M` 同时间/同决策曲线验证是否压垮 `M4`。
  2. **帧定向低成本搜索反哺训练（Macro-Only Reanalyze / ExIt）**：吸收 Sprint 4B 的关键发现——**只在 `turn (140)`、`act_assoc (88)`、`act_animals (87)` 与 `setup_keep / draft` 等高杠杆宏帧触发轻量 `K=8` 搜索（跳过 `act_build` 等低信噪比帧，算力省 6×！）**，结合中算力冠军 `BreakFast (BreakBeam)`，在 **训练早中期（`0→200M`）或未饱和的 `10maps M4` 上** 做无偏 `Direct-EV / KL-Regularized ExIt + PPO` 闭环，检验单位 GPU-hour 的 ELO 爬坡斜率能否碾压纯 0-sim PPO！

### 路线 D（搜索算法 × 神经网络联合共设计）：学习型信念模型 + 根 Q 值快头
- **痛点**：`v4.1 Gen4_Titan` 的 Determinization 目前是**均匀随机发暗牌**（忽略对手选牌、保留终局卡与拿取展示牌暴露的后验信息），且 `skip_p1_thresh` 是固定标量阈值。
- **共设计机会**：
  1. **Learned Opponent Belief Head**（预测对手暗手牌/终局卡类别后验，加权 Determinization 采样——Stage 2B 简易启发式 `BeliefFinal` 已见正信号，端到端学习型信念有望直接降低多世界方差）；
  2. **10 图 `M4 3B`（`/ema_3000M.pt`）+ `v4.1 Gen4_Titan` A100 快速基准摸底**：仅需 10–15 分钟即可补全全项目最后一块缺失标杆（`10maps 3B` 搜索上限），并作为路线 B/C/D 的统一搜索验收基准。

---

## 五、新对话开局建议节奏（紧盯 `2026-12-14 02:00` 备份大限！）

1. **T+0 ~ T+15 min**：按 [SHARED_A100_PIPELINE_OPT_HANDOFF.md](file:///f:/ark%20nova%20ai/SHARED_A100_PIPELINE_OPT_HANDOFF.md) 接入 `runtimes/arknova-a100-spec-2`（新 Session `opt-pipeline`），`cp -a /content/arknova-rs /content/research_opt`，修改独立 `gpu_lock.py`，并从本地上传或合入 `arknova_search_exp_bundle_v41.tar.gz` 到隔离目录编译（`CARGO_BUILD_JOBS=6`，装入 `/content/research_opt/pylibs`）。
2. **T+15 ~ T+30 min**：做一次完整的 **A100 训练 + 搜索 Profiling 摸底**（`train_ppo.py` 耗时分布 + `M4 3B` 跑 `v4.1 MacroPro/Gen4_Titan` 吞吐），据此与用户确认本 8 小时窗口主攻的 **Top 2 并行主线**（推荐：**路线 A 异步吞吐/在线 `V_obs` + 路线 B/C 架构或成对排序/宏帧搜索闭环**）。
3. **全程纪律**：
   - 开发调参只用 `seed=20261300` / `20300000+`；神圣留出 **`20261209` / `20261219` / `20262000`** 严格一次性终审；
   - 任何涉及搜索的改动必须过 `cargo test`（含 6-zone×4-phase Zero-Leak 与 Oracle 0-diff）与 `cargo clippy -D warnings`；
   - 汇报铁律 #5 全量指标：`WR [95% CI]`、`paired VP ± SE (t, p)`、`fail=0/trunc=0`、吞吐（`dec/s`、`s/g`、`ms/dec`、`NN/dec`）及 6 项策略多样性遥测；
   - **务必在 `2026-12-14 02:00 (UTC+8)` 前通过 HTTP proxy 将所有代码、日志、JSON 与权重回传本地隔离目录**！
