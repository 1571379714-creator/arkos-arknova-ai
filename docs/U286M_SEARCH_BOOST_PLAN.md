# `ema_286M.pt` 实战搜索与推理增强执行计划（单步 ≤ 30s，本地 7950X + RX 9070）

> 制定时间：2026-12-05
> 目标模型：现役最强冠军 `ema_286M.pt`（Phase 0 v17 + B2 解耦层次建造熵，`map0` 2p Marine Worlds + Draft + Promo）
> 运行环境：本机 WSL2（**AMD Ryzen 9 7950X 16C/32T + AMD Radeon RX 9070 15.8 GB ROCm 7.2.1 `bf16` + 32 GB 主机内存 / 15 GiB WSL2**）
> 算力约束：**每步思考时间上限 ≤ 30 秒**；并严格遵守双对话共存资源礼让协议（见 [RESOURCE_COOP.md](./RESOURCE_COOP.md)）。

---

## 1. 背景诊断：为什么旧中盘搜索 50-50，而 30s/步可以大幅涨分？

基于前序 `N = 100` 对称发牌消融与源码审计（`arknova/rl/play.py`、`arknova/rl/endgame.py`），结论非常清晰：

1. **已验证基线**：
   - `ema_286M.pt` Greedy：`+0 Elo`（对照基准）。
   - `EndgameOnlyPolicyBot`（单核、1.5s、`vp >= -18`、`6` 世界、`depth=2`）：**`54W-44L-2T (55.0%, ~+35 Elo)`**，配对分差 **`+1.80 ± 0.58 VP (t = +3.12, p = 0.003)`**。证明**只要叶节点估值足够准，搜索立刻涨分**。
   - 旧版全盘 `SearchPolicyBot`（无终局求解器）：**`50W-50L (0 Elo, p = 1.0)`**，耗时 `97.6s/局`，每局覆盖 `34.9` 步。
2. **旧版中盘搜索失败的 4 个硬伤**：
   - **硬伤 A（噪声 Critic 主导决策）**：旧搜索仅推 `1~5` 回合便用标量价值头（`v_corr ≈ 0.54`，单叶误差 `σ ≈ 0.84`）评估 `4~12` 个世界，而先验保护 `_prior_bonus` 仅 `0.004 * log(p)`，导致随机噪声每局乱改 ~35 步。
   - **硬伤 B（浪费近半推理 FLOPs）**：`play.py:263` 推演每步都调用 `self.net(batch)`（默认 `need_value=True`），但 `ema_286M.pt` 是 `--separate-value` 架构——每步白算了整条独立 Value 网络（含独立 Hex-GNN 与 Set-Attention）再把结果丢弃。
   - **硬伤 C（未用硬件并行与大 Batch）**：旧搜索运行在单核 CPU + FP32 + `max_chunk=32` + 未传 `compact_option_cells=True`，白白浪费了 7950X 多核与 RX 9070 `bf16` 大 batch 算力（可提速 **10–25×**）。
   - **硬伤 D（终局窗口太晚且缺对手反制）**：`endgame.py` 仅在 `-18 VP` 才触发，只展开我方回合内 Beam，未检验对手 Top-k 强应对，且未到 `state.over` 时仍混入 `0.45 * noisy_critic`。
3. **30 秒/步解锁的质变——全终局策略推演（Full-Game Policy Rollout）**：
   - 在本机开启 **8–12 核并行 + Cython `-O3` + RX 9070 `bf16` + `need_value=False` + `B=256~512`** 后，推理吞吐可达 **`12,000–25,000+ dec/s`**。
   - 中盘剩余约 `150` 步决策、残局剩余约 `50` 步决策 → 单步 10–25 秒足够完成 **`800 – 4,000+` 局完整推演直达游戏终局（`state.over == True`）**。
   - 依据 **Bertsekas Policy Rollout / 策略改进定理**：用原策略 $\pi_{286}$ 自己推演到真实终局算分（`engine._final_scoring`），**彻底绕开 `v_corr=0.54` 的 Critic 瓶颈**，从数学上保证严格提升实战胜率。

---

## 2. 关键路径、只读红线与双对话共存约束

### 2.1 路径清单
- **Python 主代码仓库**：
  - Windows：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\research\python-marine-draft-20261114`
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114`
- **主目标权重与集成候选权重**：
  - 主冠军：`experiments/cloud_phase0_v17_20261203/ema_286M.pt`
  - 独立对照 1：`C:\Users\Administrator\Downloads\model_405M.pt`（5090 独立从零训练，亭子率更低 `8.19 vs 9.7`）
  - 独立对照 2：`scratch/u5500/ema_225M.pt`（Exp A 独立分支，如不存在则从 Google Drive 只读说明，不主动 mutate）
- **WSL2 运行环境**：
  ```bash
  source /mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/ppo-v1/rocm-env.sh
  export ARKNOVA_FASTFORWARD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  /root/arknova-ppo/venv/bin/python ...
  ```

### 2.2 硬性隔离与安全红线
1. **严禁修改 `arknova/` 核心规则引擎文件**（`engine.py`、`state.py`、`effects.py`、`hexmap.py`、`marine.py` 等）——另一个路线 B 对话正以该目录作为 Rust 100% Parity 真值源！我们只新增/修改 `arknova/rl/` 推理搜索模块、评测脚本 `tools/` 与测试 `tests/`。
2. **严禁触碰 `research/arknova-rs`、`/root/cargo-target` 以及端口 `8787` / `18793`**。
3. **严格零信息泄漏（Zero-Leak Determinization）**：所有推演与终局求解只能在 `_determinize` 后的世界运行（重洗未知牌堆、对手未公开手牌与对手终局计分卡），每新增一个搜索模式必须配零泄漏单元测试。
4. **双对话资源礼让**（详见 [RESOURCE_COOP.md](./RESOURCE_COOP.md)）：
   - 默认推理并发上限 **`8` workers**（留 20+ 线程给路线 B 的 `cargo build` / Rust 测试）；
   - 长耗时 `N=100` 评测统一挂 **`nice -n 10`** 运行，启动前自动检查 `MemAvailable >= 4 GiB`，控制总 RSS `< 3.5 GiB`、VRAM `<= 6 GB`；
   - 吞吐基准测速前检查 `loadavg`，避免被并发编译污染计时。

---

## 3. 五大提分模块详细实施路线（单变量消融推进）

> **铁律**：每个模块独立实现、补齐单测、在 `map0`（2p Marine + Draft + Promo）上跑 **`N = 100` 对称换边发牌**（与 `ema_286M Greedy` 及前一阶段最佳版本对比），**统计显著（`p < 0.05`）才保留进主线**。

### 模块 1：高速并发推理与推演底座（预期提速 10–25×）
- **目标文件**：新建 `arknova/rl/fast_rollout.py` + `tests/test_fast_rollout.py`
- **核心设计**：
  1. **Worker 进程池（默认 8 workers，可配）**：常驻复用避免反复 fork，负责接收 `(root_state, candidate_actions, seed_batch)`，执行零泄漏 `_determinize`、批量 `G.step_trusted`、`advance_forced` 与 Cython `encode.observe(..., compact_maps=True, compact_option_cells=True)`；
  2. **主进程 GPU 批量前向**：RX 9070 + `bf16` + `torch.inference_mode()` + **`need_value=False`** + 大 batch（`B = 128~512`），彻底榨干 GPU 推理吞吐并避免小 batch ROCm kernel launch 抖动；
  3. **跨世界严格 CRN 配对**：每个随机世界 $w_d$ 复制给所有当前存活候选动作，并全程同步步进直到 `state.over == True` 或达到指定 turn depth；
  4. **单步严格截止时间保护（Hard Deadline Guard）**：只在完整 CRN 轮次间检查 deadline（绝不半轮截断破坏配对公平性），确保任何单步耗时严格 `≤ 30.0s`。
- **Phase 1 验收门禁**：
  - 单测验证：零信息泄漏（篡改真实牌堆顺序和对手暗牌后，同一随机种子下推演输出 100% 比特一致）；`need_value=False` 与原 `PolicyBot` logits 误差在 `bf16` 容差内且 argmax 一致；
  - 本机实测吞吐报告（记录 `loadavg`、RSS、VRAM、单步 10s 可完成的真实全终局局数）。

### 模块 2（主炮）：全终局 CRN 策略推演 + Sequential Halving + 多样性候选
- **目标文件**：新建 `arknova/rl/search_v2.py` + `tools/eval_search_v2.py` + `tests/test_search_v2.py`
- **核心设计**：
  1. **零 Critic 全终局目标**：直接推演至 `state.over == True`，用精确终局评分 `outcome (+1/0/-1) + 0.08 * tanh((my_vp - opp_vp) / 15.0)`（可消融纯胜率 vs 胜率+微弱分差 tie-break）。
  2. **Sequential Halving（SH）预算分配**：
     - 给定 $K$ 个候选与本步预算 $T_{\text{move}} \le 30\text{s}$：
       - 第 1 轮：全部 $K$ 候选共享 $D_1$ 个 CRN 世界（如 $K=8, D_1=32\sim64$），淘汰后半；
       - 第 2 轮：存活 $K/2$ 候选追加 $D_2$ 个新 CRN 世界，淘汰后半；
       - 决赛轮：Top-2（或 Top-3）持续追加 CRN 世界直到预算耗尽或触发置信早停。
  3. **配对统计门禁 + 自适应早停（彻底根治“噪点改好招”）**：
     - 对 Top-1 与次优候选计算**配对差值序列** $\Delta_d = v_d(a_1) - v_d(a_2)$ 的均值 $\bar{\Delta}$ 与标准误 $\text{SE} = s_\Delta / \sqrt{D}$；
     - **早停**：当样本数 $D \ge D_{\min}$ 且 $\bar{\Delta} > 2.5 \cdot \text{SE}$ 时立刻落子省时间；
     - **覆盖原策略门槛**：若推演选出的最佳招不同于 `ema_286M` 贪心招 $a_g$，且原策略高置信（$p(a_g) \ge 0.80$），要求 $\bar{\Delta}(a^*, a_g) > \tau(p(a_g)) \cdot \text{SE}$（例如 $1.5\sim2.0\,\text{SE}$）才允许覆盖，杜绝噪声误改！
  4. **结构多样性候选注入（打破 PPO 局部最优盲区）**：
     - `turn`：覆盖全部合法主行动大类 + 策略 Top-k；
     - `act_build`：策略 Top-k + **强制纳入稀缺建筑最优落点**（5 格围栏 / 爬行馆 / 鸟舍 / 大型水族馆 / 4 格围栏），由真实全终局推演裁判是否值得建；
     - `upgrade` / `upgrade_or_worker`：**强制纳入全部未升级行动卡（含 `Sponsors II`）**；
     - `setup_keep` / `action_draft`：纳入策略 Top-12~16 组合。
  5. **智能时间分配器（严守 `≤ 30s/步`）**：
     | 决策类型 | 单步预算上限 | 触发条件 |
     | :--- | :---: | :--- |
     | `setup_keep` / `action_draft` | **25–30s** | 始终开启（每局仅 2 次，杠杆最高） |
     | `upgrade` / `upgrade_or_worker` | **15–25s** | 始终开启（每局仅 3–4 次） |
     | 终局期（交模块 3） | **15–30s** | `end_by is not None` 或 `max_vp >= -28` |
     | 中盘 `turn` / 关键 `act_*` | **4–18s** | 仅当 `p_top1 < 0.94` 或存在未探索高价值结构备选 |
     | 平凡/单优子决策 | **`< 0.05s`** | `p_top1 >= 0.96` 且非关键决策，直接零耗时出招 |
- **Phase 2 验收门禁**：
  - 快速消融档（`2–3s/关键步`，`N = 100` 对称发牌）：显著击败 `ema_286M Greedy`（目标 **`≥ 58%–65%`, `p < 0.01`**）且不弱于旧 `EndgameOnly`；
  - 测出 **Scaling Law 曲线**（`1s → 3s → 10s → 25s` 胜率与配对 VP 分差单调上升）。

### 模块 3（终局收割机）：升级版零泄漏精确终局 Minimax / Best-Response 求解器
- **目标文件**：升级 `arknova/rl/endgame.py`（保持向后兼容 `EndgameOnlyPolicyBot` 原有测试 100% 通过）
- **核心升级**：
  1. **提前触发窗口**：消融 `vp_thresh = -18` vs `-25` vs `-30`（覆盖“立刻触发终局 vs 多拖一回合憋保护项目”的胜负手）；
  2. **彻底去 Critic 化**：借助模块 1 的 10–25× 速度，全部残局分支直推至 **`state.over == True`**（100% 精确 `engine._final_scoring`，零 Critic 噪声）；
  3. **2-Ply 双向最优化（我方 Beam + 对手 Best-Response）**：
     - 对我方本回合展开 Beam（如 width=4）；
     - 轮到对手时，不再盲信对手只走贪心 1 步，而是检查对手 Top-3 强应对并取对对手最有利（对我方最差）的响应，**彻底防止“我方盲目冲线触发终局，结果送对手最后一回合靠公开牌/保护项目反杀”**；
  4. **世界数扩容**：由 `6` 个世界扩至 `32–64+` 个 CRN 世界。
- **Phase 3 验收门禁**：
  - `N = 100` 对称发牌对比“模块 2 + 旧终局”与“模块 2 + 新终局”，确认额外统计显著增益（目标额外 `+20 ~ +50 Elo`）。

### 模块 4（零训练成本外部补强）：多模型集成（Checkpoint Ensemble）
- **核心设计**：利用本地已有独立训练轨迹模型 `ema_286M.pt` + `model_405M.pt`（+ 可选 `ema_225M.pt`）做 2 项独立消融：
  1. **联合候选提议（Union Proposal）**：仅在根节点同时跑 `ema_286M` 与 `model_405M`，将双方 Top 候选并集送入模块 2 的全终局推演（**几乎零额外耗时**，把 `405M` 看到的低亭子/大动物路线引入搜索池）；
  2. **集成先验/推演策略（Logit Ensemble）**：验证 `0.65 * logits_286M + 0.35 * logits_405M` 在纯 Greedy 和推演中是否带来净胜率提升（如无显著增益则直接丢弃，只保留提议并集）。
- **Phase 4 验收门禁**：`N = 100` 对称消融验证，有净增益才保留。

### 模块 5（进阶高阶上限——不动策略，仅 2 小时离线精修专用 Critic）：HL-Gauss 校准价值头 + 截断深层树搜索
> 仅当模块 1–4 全部验收通过、且希望再冲破“1 步 Rollout 视野极限（跨 2–4 回合蓄力连招）”时启动。
- **核心设计**：
  1. **完全冻结 `ema_286M.pt` 策略权重**（零策略崩盘风险）；
  2. 用模块 1 高速自博弈在本地跑 **1–2 小时**，收集 `ema_286M` 自博弈的 **50,000–100,000 局真实终局轨迹**（记录状态编码 + 真实终局胜负 + 真实终局 VP 分差）；
  3. 在本地 RX 9070 上用 **30–60 分钟**离线监督训练一个专精价值头（**ICML 2024 HL-Gauss 分类分布式价值头**，预测 51-bin 终局分差分布与精确胜率 $V^{\pi_{286}}(s)$），目标把 `v_corr` 从 `0.54` 推到 **`0.70+`**；
  4. 将模块 2 升级为 **Hybrid Deep Search（Gumbel-PUCT / 2–4 回合截断 + 校准 HL-Gauss 价值混合全终局推演）**：中盘同样 15–30 秒可展开 **2,000–5,000 个多层树节点**，真正搜出跨回合攒钱、卡休息、五格建筑连招！
- **Phase 5 验收门禁**：
  - 独立验证集上新价值头 `v_corr >= 0.68`（对比原 `0.54`）；
  - `N = 100` 对称发牌显著击败模块 1–4 组合版本。

---

## 4. 验收里程碑与时间估算总表

| 阶段 | 核心产出 | 单次 `N=100` 评测耗时（本地） | 相对 `ema_286M Greedy` 预期增益 |
| :--- | :--- | :--- | :--- |
| **基线** | `ema_286M Greedy` / 旧 `EndgameOnly` | 已测 | `+0 Elo` / `+35 Elo` |
| **Step 1** | 模块 1 高速并发推演底座 + 零泄漏单测 + 吞吐实测 | 5 分钟基准 | 工程提速 **10–25×** |
| **Step 2** | 模块 2 全终局 CRN Rollout + SH + 多样性候选 | ~25–40 分钟（`2–3s` 消融档） | 目标 **`+80 ~ +140 Elo`** |
| **Step 3** | 模块 3 深度零泄漏残局 Minimax 求解器 | ~20–30 分钟 | 累计 **`+110 ~ +170 Elo`** |
| **Step 4** | 模块 4 多模型联合候选/集成消融 | ~25–40 分钟 | 累计 **`+120 ~ +190 Elo`** |
| **Step 5** | 满血 **15–30s/步** Scaling Law 终极验收 +（可选）模块 5 校准 HL-Gauss 深搜 | ~1.5–3 小时 | 目标 **`+180 ~ +260+ Elo`** |

---

## 5. 下一步立即执行项

1. **Step 1 立即开工**：编写 `arknova/rl/fast_rollout.py`（8-worker 常驻进程池 + RX 9070 `bf16` + `need_value=False` + 严格零泄漏 CRN 推演），补齐单元测试，并实测本机真实 **全终局推演吞吐（rollouts/sec）**。
2. 根据 Step 1 实测吞吐精确设定模块 2 的 Sequential Halving 轮次配额，直接推进 Step 2 并跑首轮 `N=100` 消融。
