# Arkos 1.8 → Arkos 2.0 / M5 统一总纲：设计构思、实证知识库与避坑指南

> **最后统一合稿时间**：`2026-12-15 04:20 (UTC+8)`  
> **维护约定**：本文档为双对话（训练主线 `62d009ae` + 搜索与前沿研究线 `f8f1e94d`）合并后的**唯一权威主文档**；原 `research/opt_pipeline/designs/ARKOS_2_0_SOTA_ROADMAP_AND_EMPIRICAL_NOTES.md` 将改为指向本文档的指针，防止双份漂移。  
> **记录原则**：所有前沿点子均绑定 2024–2026 已联网核验文献出处及本轮本地 RX 9070 + 共享 A100 + 独占 L4 的真实实证数据，严格区分**已落地即用**、**`Arkos 2.0` 主线蓝图**、**高 ROI 前沿增强**与**已证伪永久避坑（`#15–#20` + Tier-3）**。

---

## 一、核心愿景与用户已拍板红线（`Arkos 2.0` 定位）

1. **统一 25 图多流派旗舰底座，取消长单图专精**：覆盖方舟动物园全部 **25 张地图**（`map0`, `plana`, `plan1a–8a`, `plan1–8`, `plant1`, `plan9–14`）。目标是不依赖单图 1B 长专精，直接以单一强底座在老 10 图上追平甚至超越 `Arkos 1.8 Map*-Pro 1B`，同时在新 15 图达到同等一线棋力。
2. **自然开启多流派**：彻底打破 `Arkos 1.8` 的 `Build II` 路径锁死（`SponII = 0%`），在**零终局奖励塑形**的前提下，让模型依据发牌与地图机制自然分化出 `Build II`、赞助商 II（`Sponsors II`）、5 选 ≤4 自由升级与自发 `W2@1w`（2 盾开人）。
3. **首选从零训练（From Scratch）**：**绝不蒸馏或热启 `Arkos 1.8` 策略权重**，彻底摆脱 `SponII = 0%` 的深度策略惯性，并完全释放 `v19` 编码与 `M5` 深度多流派架构的改造自由度。*(多教师蒸馏 + `T2-2` Reanalyze 保留为可选预案，仅在纯从零路径需要额外加速或特定对照时按需启用。)*
4. **参数量级与吞吐红线**：默认 **`M5-Base`**（约 `18M–26M`）；若通过架构非对称扩容与系统提速拉高吞吐，则按 **稳态 `>= 20k L_dec/s`** 的吞吐红线标定可承受的最大参数量。
5. **把 `1–8a ↔ 1–8` 无缝迁移用到极致**：通过 `v19` 17 家族解耦编码与 **17 家族均衡采样**最大化共享双生图梯度，防止新 7 张独立扩展图被算力稀释。
6. **核心评估标配 `EF`**：所有训练日志、天梯榜单、搜索对照和模型卡全程标配得分效率 **`EF = (VP + 114) / T`**（配合 `WR`、配对 `ΔVP`、单人回合 `T`、`V_obs ECE`、升级分布与 `fail=0, trunc=0`）。

---

## 二、已全量实证落地、可直接交接主线的核心升级

### 2.1 搜索端：`MacroSearch v4.3`（神圣 Holdout `20261209` 通过 + 综合提速 `~2.07×`）
已全部编译落盘至 `arknova_rs` wheel 与 `cuda_graph_policy.py`（零训练改动，立即赋能全部 `Arkos 1.8` 与未来 `Arkos 2.0`）：
1. **`terminal_anchor_mode = 1`**：修复原始 `v4.1` 终局锚点 45% 污染（锁定 `mode=1`，`mode=2` 已淘汰）。
2. **`Public-Info v2`**（零开销 TLS `PublicEvent` 钩子，`0` `GameState`/Oracle 漂移）：修复 `SLICE_OTHER_KNOWN` 洗牌幽灵牌、`Pouch` 1-bit 泄露、`AbProject` 不可能世界、`Zone 5` 自弃终局牌（含 `remaining_above` 抽穿失效）、`ActionDraft` R2/R3 及 `search_deck` 沉底未命中。
3. **Zero-Copy `Packed-Obs`**（`1.38×` 加速，与原版 `v4.1` 逐比特等价）。
4. **原生 `torch.cuda.CUDAGraph()`**（包裹占 `98.2%` 前向的 `_encode_state + policy_trunk`，共享 `graph_pool_handle()`）：端到端 **`1.522×`** / GPU **`1.691×`** 加速，仅增 `+53 MiB` 显存；全晚 A100 + L4 累计 **`> 1,500,000` 次 100% 命中、`0` 次 eager 回退**（完胜 `torch.compile(reduce-overhead)` 的 `cache_size_limit=8` 崩溃与 `3–6%` `bf16` 漂移）。
5. **`T1-2` Soft-Rao-Blackwell (`soft_term_anchor_turns=2`) + KataGo Dynamic Score Center (`score_center_scale=20.0`)**：压低 `mode=1` 近距方差（CRN SE 比 `0.9917×`），单臂 Dev `|VP|≤10` **`61.9% (+1.55 VP)`**、`|VP|≤5` **`58.3% (+0.83 VP)`**，且反快 `3.3%`。
6. **`T1-4` `piKL`-Boltzmann 防全知对手反制 (`opp_pikl_eta=6.0`)**（`arXiv:2112.07544`, `arXiv:2408.02380`）：将每世界对手硬最小化 `0.70*min` 改为 `w_r ∝ pi_opp(r) * exp(-eta * Q)` 软最小化，消除决定化世界里对手“偷看我方暗手牌/终局牌”的全知幻觉；单臂 Dev `+2.04 ± 1.63 VP`（7/10 图正、零额外耗时 `1.001×`）。

**硬核验收数据**：
- **Dev `20261300`（`100g`，`t12+t14` vs `v4.2 G2d-m1`）**：**`56.0% WR`，`+2.63 ± 1.59 VP`**（超加性协同，8/10 图正，双座位 `62%/50%`）。
- **神圣 Holdout `20261209`（`100g` 一次性直面原版 `v4.1`）**：**`54.0% WR`**（双座位 `56%/52%`），胶着局 **`|VP|≤10` 达 `57.45% (27-20)`、`|VP|≤5` 达 `68.42% (13-6)`**，综合提速 **`~2.07×`**（L4 `43.26 s/g`）。

### 2.2 `Arkos 1.8` 10 图专精与 `v4.3` 搜索联动实证（支持统一 25 图底座的核心依据）
- **0-sim 终局实证（`10/10` 专精、`17/17` 模型全部发布，100,000 局 10 图专精校准矩阵 + 12,000 局全 10 图 `vs Map0 3B`，全程 `fail=0, trunc=0`）**：
  - **10/10 单图专精 0-sim 全面碾压旧 `Omni 3B (M4 10.9M)`**（`1,000g` 镜像：`+4.32 ~ +8.01 VP`, `ΔEF +0.14 ~ +0.28`, `t=+7.39..+14.76`, `p < 1e-12`），证明 `10.9M` 难兼顾多图，**统一 25 图底座必须扩容到 `M5`**；
  - **10 图专精 Tour 梯度终榜**（`45 × 2,000g` 异图）：神级 `MapA (93.46%, EF=4.63)` >> `Map0 (78.42%, EF=4.32)` >> Tour S 档三巨头 `Map7A (59.24%) / Map3A (56.73%) / Map2A (56.10%, Tour 最高 EF=4.06, +2.86% 跃升)` > 独档 A 级守门员 `Map4A (52.21%, EF=3.98)` > 高度压缩的 B 档四图 `Map6A (45.00%, +3.62% 跃升) ≈ Map5A (44.92%) ≈ Map1A (43.11%) ≈ Map8A (42.69%, EF=3.77)`；
  - **`Map0-Pro 1B` vs `Map0 3B`（12,000 局全 10 图）**：2,000 局镜像几乎打平（`48.5% vs 51.5%`, `-0.45 VP, p=0.28`, `EF 4.19 vs 4.20`）；异图对抗全 9 图 `Map0 3B` 胜率微领（`78.83% vs 78.42%`），而 `Map0-Pro 1B` 净胜分与 `EF` 反超（`+18.75 vs +18.14 VP`, `EF 4.32 vs 4.30`）。
- **提议 A2（`Arkos 1.8 Map*-Pro 1B × MacroSearch v4.3`，Dev `20261300`，60g/臂，`fail=0, trunc=0`）**：

| 测试臂 | 主场图 | 对阵（同配 `v4.3`） | 0-sim (`200g`) WR / ΔVP / `ΔEF` | **`v4.3` (`60g`) WR / ΔVP (`p`)** | **`v4.3` `EF` (A vs B)** | 机理结论 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **A2-1** | `plan5a` | `Map5A-Pro 1B` vs `Omni 3B` | `59.8% / +4.58 / +0.144` | `42.5% / -1.13 ± 2.27 (0.62)` | `4.105` vs `4.149` | 常规图上 `Omni 3B` 靠搜索暴涨 **`+0.422 EF`** 抹平单图专精 0-sim 优势（**大力支撑统一底座 + 取消长专精**） |
| **A2-2** | `plan6a` | `Map6A-Pro 1B` vs `Omni 3B` | `61.3% / +6.93 / +0.226` | **`66.7% / +9.47 ± 2.54 (0.0002)`** | **`4.119` vs `3.799`** | 空间特异图专精优势在搜索下放大至 **`137%`**，说明 `M5` 必须加强空间表征与单图样本占比 |
| **A2-3** | `plan5a` | `Map5A-Pro 1B` vs `E_S_A2` | `53.2% / +0.50 / +0.007` | **`63.3% / +7.17 ± 1.94 (0.0002)`** | **`4.220` vs `3.985`** | `Build II` 吃进近 **3×** 搜索红利（`+0.355` vs `+0.127 EF`，`GPU 457s vs 213s`）；`E_S_A2` 仅 350M 且 `Build I` 树窄 |

### 2.3 训练管线已验证正收益组件（`Arkos 2.0` 全量标配）
1. **Track #2 吞吐与全阶段 `V_obs`**：大 Batch（`2×2048×32`, `mb=2048`, `pack-len-align 16`）+ 训练期 `obs-val-coef 0.0`（零漂移守卫 + 暖 `EMA.updates`）+ 独立 `obs_only_params` 梯度裁剪 + 训后 `fit_vobs --val-horizon 420`（全阶段 `ECE = 0.72%–1.73%`, `frozen_drift=0.0`, `v_obs_priv_leak=0.0`），实测提速 **A100 `+46.6%` / L4 `+27.3%` / RX 9070 `+10.0%`**。
2. **跨后端 CUDA↔ROCm 断点续训补丁**：在 `train_ppo.py` `optimizer.load_state_dict(...)` 后必加 `for pg in optimizer.param_groups: pg["fused"] = bool(use_fused_adam)`（已合入双边代码）。
3. **12 个无偏持续收益/发展潜力辅助头（`use_inc_aux`, `pol_coef=0.0`，零奖励塑形）**：拟合真实剩余回合（`R²=0.944`）、剩余休息数（`R²=0.899`）、未来净得分（`R²=0.890`）、下次休息收入（`R²=0.695`）等；4 图 `M4-Free5 P2` 同搜赢 `Omni 3B` `+2.77 VP / 56.0%`，零样本未见 6 图达 `58.3% / +2.23 VP`。
4. **轻度 `W2@1w`（5% 课程）+ 条件升级帧反灭绝 `--upg-rkl-coef` + `--logit-z-coef 0.0015`**：
   - `W2@1w` 在 `100% FREE` 自由退火后自然保留 **`2.0%–2.6%`** 自发 2 盾开人（原生 `Omni 3B / Pro 1B` 均为 `0%`）；
   - `--upg-rkl-coef` 仅在 `n_valid_upg >= 2` 的升级帧上计算升级条件 softmax 下的 `RKL(U || π_cond)`，代数严格保证 **`∂/∂z_worker === 0.0`、`∂/∂z_harbor === 0.0`**，打破升级分支零梯度死锁，进度 `30%–40%` 后线性退火归 `0.0` 纯胜负自由收敛。

### 2.4 多流派根因定位与提议 B（`style_film_pol`）终局证伪（省下巨量试错算力！）
1. **赞助商 II 战力实证（提议 A1）**：仅在 `plan5a` 训了 `87.5M`（`Map5A-Pro` 的 1/11）的纯赞助商 II 专家 `E_S_A2`（`94% SponII`）在 4 图上对 `Omni 3B` 达 `57.0% / +1.46 VP`（Split-Det **`+3.01 ± 1.29 VP, p=0.0197`**），并在 `plan5a` 0-sim 硬刚平 `Map5A-Pro 1B`（`+0.50 VP, ΔEF +0.007, p=0.76`）。
2. **单主干硬混 `-6.3 VP` 断层（`supp_diag.json`）**：单一无条件 `10.9M` 策略主干混训 `Build II + Sponsors II` 时，`P1/P2 [forbid=build]` 崩跌至 `37%–39% / -4.86 ~ -5.17 VP`——根源是第 1–10 回合 `Build I` 时期小建筑几何纪律截然相反（`Pav=7.5/Kiosk=4.2` vs `Pav=2.18/Kiosk=0.94`）。
3. **提议 B（单层 post-trunk `style_film_pol`，`plan5a` `80M` PPO + 三道硬门禁，`04:17` 终局定案：`FAIL_NO_SUFFICIENT_SEPARATION_NEEDS_DEEPER_ARCH`）**：
   - 虽然 `Stage B0` 双师 KL 热启（231s）曾短时达到 `z=1 56% / z=2 52%`，但经过 `80M` PPO 自由演化后，三道反作弊门禁（`plan5a`, 100g/臂, `fail=0, trunc=0`）给出了极其清晰的建筑学判决：

| 门禁 | 对阵（`plan5a`, 100g） | WR (`p`) | 配对分差 ± SE | `EF` A vs B (`ΔEF`) | A 亭/售货亭（vs B） | 判定 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **B-1** | `Arkos2.0 [z=1]` vs `Map5A-Pro 1B` | `47.5% (0.60)` | `-1.48 ± 2.24` | `3.870` vs `3.918` (`-0.048`) | `6.57(32%) / 4.05` vs `7.92 / 4.24` | **PASS** |
| **B-2a** | `Arkos2.0 [z=2, forbid=build]` vs `Omni 3B` | `45.0% (0.25)` | `-2.25 ± 2.06` | `3.741` vs `3.797` (`-0.055`) | `3.47(26%) / 2.05` vs `8.01 / 4.60` | **FAIL** |
| **B-2b** | `Arkos2.0 [z=2, forbid=build]` vs `E_S_A2` | `51.5% (0.75)` | `-1.76 ± 2.03` | `3.729` vs `3.789` (`-0.061`) | **`4.48(31%) / 1.94` vs `1.76(16%) / 0.86`** | **FAIL** |
| **B-2c** | `Arkos2.0 [z=2, forbid=build]` vs `Map5A-Pro 1B` | `42.0% (0.09)` | `-5.94 ± 2.20 (0.007)` | `3.772` vs `3.958` (`-0.185`) | `3.48(27%) / 1.68` vs `7.73 / 4.44` | 诊断 |
| **B-3** | `Turn 1–10 (upg_cnt=0)` `act_build` 分歧率（`n=512`） | — | — | **`top1_disagree = 4.69% (24/512)`**, **`build_cat_disagree = 3.91%`**（远低于 `>= 15%`！） | — | **FAIL** |

> **关键根因结论（永久记录为避坑项 `#20`）**：单层 post-trunk `style_film_pol` 只把 `-5.17 VP` 差距收窄了一半到 `-2.25 VP`，因为它在 `model_ppo.py` 中**仅调制了 `hex_gnn + policy_trunk` 之后的全局向量 `state`**，而送进 `_score_options` 真正决定每格“盖亭子 / 售货亭 / 围栏”的**逐格空间特征 `actor_cells`（以及 `hex_gnn` / `SetFiLM` / `_ResBlock`）仍是 100% 无条件共享的**！因此 **`Arkos 2.0 / M5` 必须把流派条件化或隐式多专家路由前置注入 `hex_gnn`（`actor_cells`）、`SetFiLM`/跨实体注意力层与 `_ResBlock`**，绝不再做单层 post-trunk FiLM！

---

## 三、`Arkos 2.0` 统一 25 图工程蓝图（Phase 1：引擎与 `v19` 编码）

### 3.1 25 图代码库现状审计
冻结 Python Oracle（`data/marine-maps.json`、`arknova/maps.py`、`arknova/map_rules.py`、`arknova/rl/encode.py`）已具备全部 25 图规则真值与静态棋盘编码（`MAP_NAMES=25`, `BOARD_BONUSES=23`, `SPECIAL_SITES=26`）。Rust 引擎（`arknova-core`）现状：

| 地图分组 | 数量 | 清单 | Rust 现状 | 工程量与验收门禁 |
| :--- | :---: | :--- | :---: | :--- |
| **已有经典 10 图** | 10 | `map0`, `plana`, `plan1a`–`plan8a` | ✅ 已完备 | 无需改动 |
| **批次 1：原版基础图** | **8** | `plan1`–`plan8`（非 A 面） | ❌ 未入 `BoardId` | **极低（零新规则）**：复用 `1a–8a` 的 `_family(1..8)` 规则与 JSON schema，补 `BoardId` + 加载 + 100% Parity |
| **批次 2：扩展/锦标赛图** | **7** | `plant1`, `plan9`–`plan14` | ❌ 未实现 | **中等（专属机制）**：补通用钩子（`full_coverage`, `paired_development`, `worker_slots`）+ 下列 7 图规则，**逐图过 100% Rust↔Python 逐手 Parity（`0` 动作差 / `0` 分差 / `0` 编码差）** |

**批次 2（7 张新图）专属机制清点**：
- **`plant1`（锦标赛 1）**：`scavenging`（洗弃牌堆抽 3 选 1）、`mark`、`optional_play_sponsor_for_money`。
- **`plan9`（地理动物园）**：`continent_areas`、`claimed_continents`、5 选 1 大洲奖励、全大洲 +1 保护点、`optional_play_sponsor`。
- **`plan10`（救援站）**：`rescue_digging`、弃牌堆最多 3 张 `rescued_animals`。
- **`plan11`（洞穴）**：5 张卡/洞穴规则（`effects.py:881`）、`store_hand_card` / `return_stored`（每张存牌休整 +2 金币）、`return_association_worker`（`extra_shift`）。
- **`plan12`（人工智能）**：`ai_markers`、`mark_display_animal`、`adapt`（抽/弃终局计分卡）。
- **`plan13`（设计图）**：四分区 `regions`（`region_north/east/south/west` 完整后休整持续收益）、`mark_display_animal`。
- **`plan14`（泻湖）**：`wave`（弃最低占用展示区卡）、`shark`（弃指定展示区卡得吸引力）、`defer_display_refill_to_turn_end`、`personClassification`。

### 3.2 最大化 `1–8a ↔ 1–8` 无缝迁移（3 项实操设计）
1. **`v19` 家族解耦编码（取代孤立 25 维 One-Hot）**：
   - 保留 Hex-GNN 逐格读取 58 格真实地形/奖励/特殊格的同时，将全局地图标识改为 **「17 维家族机制 Multi-Hot + 1 维 `is_alt_side (A面)` + 扩展图动态状态标量（`rescued_animals`, `claimed_continents`, `stored_cards`, `ai_markers`, `regions` 掩码等）」**。
   - `plan1` 与 `plan1a` 共享 100% 机制通道与 ~90% Hex-GNN 空间特征，梯度跨正反面天然共享；扩展图间共享奖励（`mark`, `scavenging`, `clever`）亦可跨图泛化。
2. **按「17 家族」而非「25 原始 ID」做均衡采样（核心防偏科！）**：
   - 若 25 图均分 `4%`，`1–8` + `1a–8a` 会吞掉 `64%` 算力，而 7 张独生扩展图每张仅剩 `4%`（算力减半）。
   - **家族均衡配比**：**9 张独生图**（`map0, plana, plant1, plan9–14`）各占 **`~5.8%`**（合计 `~52%`）；**8 对双生图**（`plan1/1a` … `plan8/8a`）每对合计 **`~6.0%`**（正反面各 **`~3.0%`**，合计 `~48%`）——让新 7 图算力提升 **`+45%`**，同时双生图靠迁移依然保有充足样本！
3. **老 10 图专精作「零样本标尺 + 中后期陪练」，绝不作策略热启**：
   - Phase 1A 完工后花 2 分钟实测 `Arkos 1.8 Map{1..8}A-Pro 1B` 在 `plan1–8` 上的零样本棋力基线；
   - `Arkos 2.0` 从零跑过 `~500M`、多流派自然站稳后，按 **`10%–15%`** 引入 10 张 `Arkos 1.8 *-Pro 1B`（顶级建造流）+ `E_S_A2`（顶级赞助商 II 流）作为外部冻结陪练池。

### 3.3 25 图健康对局课程（严防 Phase 0 崩盘坑）
- 早期（`0 → 300M`）：纯同图镜像建立全部 25 图基础棋力 → 用本地 RX 9070 花 ~15 分钟测出 **25 图真实强度梯度** → 中后期采用 **`60%–70%` 同图镜像 + `30%–40%` 同梯度/相近强度异图（期望胜率控在 `38%–62%`）+ PFSP 历史对手池**，防止弱图沦为陪练沙包。

---

## 四、`M5` 骨干设计、单卡真提速与多卡并行路线

### 4.1 `M5-Base` 非对称扩容 + 深度多流派架构（整合 `T2-6` + 提议 B 教训）
在 `M4 (10.9M)` 中，计算热点在跑于 `B × 35` 卡槽的 `set_blocks / score_opts`，而跑于 `B × 1` 状态的 `trunk / hex_gnn / heads` FLOPs 占比小：
1. **低算力高容量非对称扩容**：保持 `card_dim = 128` 轻快，将参数集中加码到 **`trunk_hidden: 640 → 1024`**、**`trunk_blocks: 3 → 4`**、**`hex_gnn: 48×2 → 64×3`**（总参数翻倍至 **`~22M–26M`**，FLOPs 仅增 **`~12%–15%`**）。
2. **前置多流派解耦（修复 `#20` 根因！）**：将流派条件化或隐式 Policy MoE / `style-LoRA`（由起手牌 + 地图家族路由或供 `MacroSearch` 跨流派比选）**前置注入 `hex_gnn`（直接调制 `actor_cells`）、`_ResBlock` 与跨实体注意力层**，确保 `Turn 1–10` 建造空间特征（`Pav/Kiosk` vs 围栏/地图奖励）能真正分化。
3. **`T2-6` 下一代前沿组件清单（按消融门禁逐步并入）**：
   - **16-Token 跨实体注意力（Cross-Entity Attention）+ 精准图标计数（`count_set`）**：打破 `v18` 卡牌塔与地图 `hex_gnn` 早期割裂及保护项目/赞助商复合图标计数盲区（回应 `plan6a` `+9.47 VP` 暴露的空间泛化瓶颈）。
   - **SimBaV2 超球面归一化 + 41-Bin `HL-Gauss` 价值头**（`arXiv:2502.15280`, `arXiv:2403.03950`）：保障十亿级长训特征范数有界不衰减、精细校准胜率与分差尾部。
   - **关键帧门控 PCR（Search-in-Training）**（`arXiv:1902.10565`, `arXiv:2504.04395`）：仅在 4–6 个核心战略帧（`SetupKeep`, `ActionDraft`, `Upgrade`, `UpgradeOrWorker`, 关键休息/项目回合）以小比例开 `K=8` Gumbel 轻量搜索训练，打破 0-sim 局部近视而不拖垮吞吐。
   - 保留全套已验证底座：**12 无偏辅助头（`use_inc_aux`）+ 全阶段 `V_obs` (`val_horizon=420`) + 轻度 `W2@1w` + 退火归零 `--upg-rkl-coef`**。

### 4.2 单卡真提速方案（经 `#15` 实测剖面纠偏，锁定 `>= 20k L_dec/s`）
> **关键纠偏（来自另一对话 `profile_m4.json` 实测）**：A100 训练是 **94.8% GPU 瓶颈**（`gpu_fwd_act 870ms > trn_fwd 625ms`，而 `rust_step` 仅 `337ms`）！因此**不要盲目在 A100 上做 Sample-Factory 式 1-step-lag CPU/GPU 异步重叠（已列为避坑 `#15`）**；本地 RX 9070 也必须先做同口径 `rust_step` vs `gpu_fwd_act` vs `trn` 精确拆时，绝不凭直觉猜测瓶颈！

真正高 ROI 的单卡提速抓手：
1. **给训练 rollout 的 `gpu_fwd_act` 接入原生 `torch.cuda.CUDAGraph()`（最高优先级！）**：把 `v4.3` 已实证 `1.691×` GPU 前向加速、`>1.5M` 次 `0` 回退的原生 CUDA Graph 搬进 `train_ppo.py` 的 32 步 rollout 前向，直接打掉 A100 占比近半的 `870ms` GPU 推理热点（零样本效率损失，且无需改变 PPO 数学！）。
2. **Track #2 大 Batch 与对齐**：保持 `2×2048×32, mb=2048, --pack-len-align 16, --obs-val-coef 0.0`。
3. **本地 RX 9070 专项**：WSL2 补装 `g++` 解锁 `--compile-score-opts`，并先跑细粒度计时确认 `rust_step` 占比，只有当本地 CPU 占比 `> 35%` 时才考虑本地轻量异步步进。

### 4.3 多卡并行三条路线对比（核心：必须同步带入更多 CPU + GPU 算力）
| 路径 | 适用硬件 | 预期有效吞吐 (`M5-Base`) | 工程改造成本 | 样本效率风险 | 适合场景与门禁 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. 单机多卡标准 `DDP`** (`torchrun`) | 外部租用 **2×/4× GPU + 32–64 vCPU** | 2卡 **`~50k–65k`**<br>4卡 **`~95k–120k`** | 极低（~50 行） | **最低（近 0 损失）**；25 图大 Batch 更稳 | 愿意租多卡云机、12h 冲 5B 决策 |
| **2. 跨机异构合体 (`DiLoCo-PPO`)** | **复用现有**：A100 + L4 + 本地 RX 9070（3 GPU + 40+ 线程） | 三机合力 **`~55k–75k`** (`2.3–2.6×`) | 中等（~250 行：`int8/bf16` 增量 `Δθ` + 外层 Nesterov） | **中等**（**必过 50M 等决策数消融门禁**再放大！） | 各机本地跑 `K=4–8` 步，仅传 `25–50 MB` 增量（带宽仅需 `~10 Mbps`），支持异构加权 |
| **3. 多机 League / 流水线并行** | **复用现有**：A100 + L4 + 本地 RX 9070 | 主训练单卡，研发总周转 **`2–3×`** | 极低（靠 ckpt 共享） | **0 风险**（不改 PPO 数学） | 主机专心训 25 图底座，副机同步孵强风格 Exploiter、跑 25 图矩阵、`V_obs` 与 `v4.3` 评测 |

---

## 五、其余高 ROI 2024–2026 前沿点子（按优先级排序）

| 优先级 | 代号与名称 | 文献/出处 | 核心机制与价值 | 启用时机与验收门禁 |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **`T2-5` 冻结 TensorRT FP16 推理导出** | KataGo / Lc0 Ada (`SM 8.9`) | 将已定型的 `Arkos 1.8` 10 张 `Pro 1B`（及未来冻结 `Arkos 2.0`）导出静态分桶 TensorRT FP16，在 CUDA Graph 之上融合 GEMM+SiLU/RMSNorm，再抠 **`1.4–2.0×`** 搜索速度 | **立即可做**（赋能 `Arkos 1.8 + v4.3`）；门禁：logits 误差 `<= 1e-2` 且实测 `>= 1.4×`（**禁对 M4 窄层盲目上 FP8**） |
| **P2** | **`T2-4` KataGo 乐观策略头（Optimistic Policy Head）** | `KataGoMethods.md` | 在 `state.detach()` 上外挂轻量乐观头，仅对 `A > 0` / 高分位招加权训练（**对主干 `0.0` 梯度漂移**），`MacroSearch` 根节点混合 `0.80*pi + 0.20*pi_opt`；专治单图专精 logit 过尖导致搜索触发率偏低（A2-1 实测升级帧仅 `5.6%` vs `Free5 P2` `20.2%`） | 并入 `Arkos 2.0` 或直接微调头测试；门禁：Dev `20261300` 等算力 `200g` 胜 `v4.3` 基线 |
| **P3** | **`T2-3` `Ataraxos` 零泄露神经信念头** | `arXiv:2511.07312` | 在 `Public-Info v2` 硬约束之上，离线训练严格只读公开 `v18/v19` + 公开历史摘要的轻量头，为 `determinize.rs` 暗手牌/`SetupKeep`/未亮终局牌抽样加权；搜索根节点仅算 1 次（`~0 ms`） | `Arkos 1.8` / `2.0` 搜索端增强；门禁：`v_obs_priv_leak == 0.0` + Dev `200g` `p < 0.05`（预期 `+0.5–1.5 VP`） |
| **P4** | **`T1-5` 衰减 `MMD k3` + 战略帧 `KL-Cov` + `DAPO Clip-Higher`** | `arXiv:2206.05825`, `2505.22617`, `2503.14476`, `2509.26114` | 代码已内置默认关闭：`MMD k3` + 战略帧过滤 `KL-Cov` 防自由微调期向单一流派塌缩（无奖励塑形）；`DAPO eps_high=0.28` 助稀有高优招（`SponII`、`W2@1w`、稀有 combo）爬坡 | `MMD/KL-Cov` 适用于多流派自由稳态微调；`DAPO` 仅在开启 `epochs >= 2` 时启用 |
| **P5** | **`T2-2` 离线 Reanalyze（备选预案）** | LightZero / MuZero | 复用已存轨迹离线重打教师目标省采样 | **可选备选**：默认遵从用户“从零训练”路线；仅当未来需要多教师蒸馏或迭代 ExIt 时按需开启 |

---

## 六、已实证证伪 / 降级 / 永久排除清单（严禁重复踩坑！）

### 6.1 本轮新增 6 条实证死胡同（承接历史 14 条，编号 `#15–#20`）
| 编号 | 被证伪方案 | 实证铁证与根因 | 替代正解 |
| :---: | :--- | :--- | :--- |
| **#15** | A100 上 1-Step 异步 Rollout/Learner 重叠（Sample Factory 式） | `profile_m4.json` 实测 A100 为 **94.8% GPU 瓶颈**（`gpu_fwd_act 870ms > trn_fwd 625ms`，`rust_step` 仅 `337ms`），重叠仅能藏少量 CPU 时间甚至引发 GPU 争抢 | Track #2 大 Batch（实测 **`1.466×`**）+ 把原生 **`CUDAGraph()`** 搬进训练 `gpu_fwd_act`；本地 RX 9070 亦须先精确剖面拆时 |
| **#16** | `terminal_anchor_mode = 2` | Dev `100g` 仅 `48.5% WR` 且方差更高 | 锁定 **`terminal_anchor_mode = 1` + `T1-2` Soft-Rao-Blackwell** |
| **#17** | **`T1-3` Top-Two Paired-CRN Racing** | L4 `100g` 实测 **`44.5% WR / -2.74 ± 1.69 VP`** 且 **`GPU A/B = 1.109×` 更慢**（平均 batch 砍半 `1408→731`，CUDA Graph 调用暴涨 `+55%`） | 永久删除，改用 **`T1-2 + T1-4`** 零开销满 batch 组合 |
| **#18** | **Track #3 `Vrank-M4` & `T2-1` 浅层 `t+8` 重排小头 / 成对比较器** | `diag_c1_offline.py`（33,891 对 / 5 折 CV）：镜像局叶子分半信号方差 **`0.0`**（一致率 `47.1%`）；`CompactPointwise` `+0.07%`、`Pairwise` `+0.23% / root -0.22%`（`p>0.55`），原生 `V_world`（`64.25%`）已过噪声上限 | 仅保留 12 无偏辅助头做**主干表征正则（`use_inc_aux`）**，放弃浅层叶子重排小头 |
| **#19** | **单一无条件主干硬混 `Build II + Sponsors II` + 单干升级 ExIt** | `supp_diag.json` 实证 `P1/P2 [forbid=build]` 仅 `37%–39% / -4.86 ~ -5.17 VP`（**`-6.3 VP` 断层**），`G-S1 ForceExpandAll5` 也只剩 `2% SponII (-0.24 VP)` | 策略端深层条件化 / 多专家路由 |
| **#20** | **仅单层 post-trunk `style_film_pol`（不调制 `actor_cells` / `hex_gnn`）** | 提议 B `plan5a` `80M` PPO 终局定案：`B-1 PASS (47.5%)` 但 **`B-2 FAIL`（vs `Omni 3B` `-2.25 VP`、亭子仍高达 `4.48 vs 1.76`）**、**`B-3 FAIL`（`Turn 1–10 act_build` 分歧率仅 `4.69%`，远低于 `>=15%`）**——因为送进 `_score_options` 的逐格空间特征 `actor_cells` 仍 100% 无条件共享 | **`Arkos 2.0 / M5` 必须把流派条件化 / 隐式 MoE 前置注入 `hex_gnn`（`actor_cells`）、`_ResBlock` 与跨实体注意力层** |

### 6.2 豁免监控项与 Tier-3 永久淘汰清单
- **`T1-6` Parseval 正则 (`arXiv:2412.07224`)**：全线实测确认 `M4 3B / Arkos 1.8` 毫无权重石化（`pol_frob` 稳在 `65.8–66.5`），保留 0 开销监控即可，无需开启。
- **Tier-3 永久淘汰（9 项）**：`CrossQ`（BatchNorm 多阶段漂移崩溃）、`DOMiNO / TrajeDi / MEP`（内禀多样性奖励违反无塑形红线）、`Suphx` 共享主干 Oracle Guiding（`v_obs_priv_leak > 0` 风险，已被独立 `obs_value_trunk` 替代）、`Dr. GRPO / GSPO / CISPO`（不适配 `turn_gae` critic PPO）、完整 PBS `ReBeL / SoG / ESCHER / PDCFR+ / LAMIR`（牌堆隐状态 `>>10^100` 不可解且已有 `0.02 ms` Rust 引擎）、`CVaR` 世界聚合（破坏 `K=24` 配对 CRN 方差抵消）、`Mahjax` GPU 环境重写（250+ 卡嵌套状态机严重 warp divergence）、`M4` 窄层盲目 L4 `FP8`（`48d/128d/160d` 掉精度，须待 `M5 >= 1024d` 再测）、盲目 ReLU `ReDo` 重置（`M4` 为 40 层 `SiLU + 23 RMSNorm`，无 ReLU 死神经元）。

---

## 七、分阶段实施路线、常驻标尺与待拍板项

### 7.1 分阶段路线（Phase 0 → Phase 3）
- **Phase 0（✅ 已于 `2026-12-15 04:40` 100% 圆满收官！）**：
  - ✅ 另一对话已完成 `MacroSearch v4.3`、提议 A2 与提议 B（`#20` 定案），A100 已清零回传；
  - ✅ 本地 RX 9070 已收官 **`Arkos 1.8 Map4A-Pro 1B`（`10/10`）**，同步 `17/17` 模型注册表，完成 **100,000 局 10 图校准矩阵**与 **12,000 局全 10 图 `vs Map0 3B`** 终榜，RX 9070 GPU 已释放交接给 `18793` 前端做 `v4.3` 验证。
  - *(零重训附赠项)*：将全部评估/前端切换至 **`MacroSearch v4.3`**，并可择机对冻结的 `Arkos 1.8` 10 张 `Pro 1B` 跑 **`T2-5` TensorRT FP16** 导出。
- **Phase 1（✅ 已于 `2026-12-15 05:55` 100% 圆满收官！本地分支 `arkos20-25map @ 00f7c7d`）**：
  - ✅ **1A（原版基础 8 图 `plan1`–`plan8`）**：`8×25=200` 局 `128,709` 决策 `0.00e+00` Parity；完成 **8,000 局 `1a–8a → 1–8` 零样本迁徙基准**（`8/8` 专精全胜 `Omni 3B`，均值 **`57.5% WR / +4.48 VP / EF 3.85 vs 3.72 (+0.13) / 72.2%` 保留率**，`plan6` 达 `101.1%`）；
  - ✅ **1B（扩展/锦标赛 7 图 `plant1, plan9`–`plan14` + 全 25 图 `v18` 对齐）**：完整移植 7 图全部规则与 Plan 11 `stored_cards` Zone 3 零泄漏确定化；**全 25 图总门禁（`25×20=500` 局，`320,016` 决策，`53,897` 次 `v18` 编码校验）`0` 状态/动作/分差、`max_obs_diff = 0.00e+00`**，且 7 图全部专属机制覆盖率 `100%`（含 `plant1` 弃牌加力、`plan9` 五大洲奖励、`plan10` 救援动物、`plan11` 存牌/返牌及 5 卡升级、`plan12` AI 掩码 `18,543` 次、`plan13` 四分区休整 `3,800` 次、`plan14` 泻湖人物赞助商与鲨鱼）；
  - ✅ **1C/1D（`v19` 17 家族解耦层 + 17 家族均衡采样器 + `Arkos 1.8` 100% 向后兼容）**：新增 `python/ppo/v19_map_features.py`（17 家族 + `is_alt_side` + 17 跨图机制多热，默认关闭，**保持 Rust `v18` 协议逐比特不变**，`Arkos 1.8 Omni 3B` `strict=True` 无缝推理全 25 图）与 `--map-weights family_balanced`（9 独生图 `5.882%` / 8 对双生图各 `2.941%`），`25/25` Rust 单测 + `5/5` Python 单测 + `50` 局 10 图回归全部通过。
- **Phase 2（✅ 已于 `2026-12-15 08:30` 100% 圆满收官，`G2-1 / G2-2 / G2-3` 三门禁全部一次实测通过！本地分支 `arkos20-25map @ c6d1b91`）**：
  - ✅ **Wave 1（`1cc5ffb`）**：移植零成本 `public_events.rs` + `collect_inc_aux` 12 无偏辅助头 + Track #4 `gae.py`；修复 `plan9` 罕见 `relocate.rs::aquarium_apply` 栈序 bug（50 局 `plan9` Parity `0.00e+00` + `29/29` Rust 单测通过）；落地非对称 `M5-Base (28.01M)` + **前置无标签 Policy MoE**（融合 BF16 `_MoELoRA` 直接注入全部 3 层 `hex_gnn` `actor_cells` 与 4 层 `policy_trunk` `_MoEResBlock`，纯公开路由器 `0.00e+00` `priv_*` 泄露）+ `upg_rkl`（代数保证 `d/dz_worker===0`）+ 无状态精确 `W2@1w` 课程掩码 + 原生 **`CudaGraphRolloutRunner`**（A100 `fused-AdamW` 原地更新验证通过，`cg_fb=0`）+ WSL2 `g++ 13.3.0`；Map 11 五升级全链路审计零隐患。
  - ✅ **Wave 2 + Wave 2B（`d640050` → `b0ff9c5` → `c6d1b91`）**：
    - 清除 `apply_w2_1w_mask_to_logp` 热循环 GPU→CPU 同步（A100 rollout 直降 **`-38.2%`**）；
    - 新增双向 21-Token **`CrossEntityBridge`**（16 张 `count_set` 卡牌协同 token ↔ 4 个空间地图区域 token ↔ 1 个全局/`v19` 上下文 token，双层 Pre-Norm SDPA + LayerScale，反向残差回灌 `actor_cells`，`0.00e+00` `priv_*` 泄露）；
    - v1 `50M` 门禁诊断发现 `policy_trunk` 低秩小初始化导致 trunk 专家差值仅 `0.9%` 且 `0.15*row_ent` 过早冻死路由（`0.0088`），遂在 Wave 2B 升级为 **真 50/50 共享 + 4 专家满幅融合 MoE-FFN（`--moe-split-ffn`，每专家 `r=256`，`state_gamma/beta` 逐专家 FiLM）+ 路由器目标熵下限（`bal_loss + 0.08 * relu(row_ent - 0.35)`）**，最终锁定 **`M5-Large v2 (43.96M)`**！
  - ✅ **实测全 25 图吞吐标定（`G2-2 PASS`，大幅领先 `>= 20k L_dec/s` 红线！）**：
    - 本地 RX 9070：`M4 (10.91M)` **`41,876 L_dec/s`**；`M5-Base (28.01M)` **`22,659.5 L_dec/s`**（`3.41 GB` VRAM）。
    - Colab A100-40GB：`M4 (CG)` **`44,298 L_dec/s`**；`M5-Base (28.01M)` `mb=2048/4096` **`35,985 / 55,055 L_dec/s`**；`M5-Large (40.60M)` **`36,387 / 53,942 L_dec/s`**；**`M5-Large v2 True-MoE + CrossEntityBridge (43.96M)`** 全 25 图稳态 **`25,747 L_dec/s`**（`cg=29,120/0` 零回退，`trunc=0`）。
  - ✅ **`G2-3` 50M 硬门禁全项实测通过（`arkos20_m5l_v2_25map/ema_50M.pt`，本地 RX 9070）**：
    - **`#20` 根治硬门禁 PASS**：全 25 图 `Turn 1–10 (upg_cnt=0) act_build`（`n=512`）强控四专家 `any_top1_disagree` = **`16.60%`**（`>= 15%` 达标，`KL=0.1202`，达提议 B `4.69%` 的 **`3.5×`**！）；全盘四专家自然特化为局势阶段/策略分工且绝对均衡（`moe=[0.250, 0.252, 0.248, 0.251]`、`row_ent=0.337`）；
    - **全 25 图 400 局 0-sim 贪心（`trunc=0`，单图仅 `2M`！）**：全 25 图均值 **`VP=+8.56, T=46.08, EF=2.6614`**；`orig8 EF=2.6688` vs `alt8 EF=2.6197`（无缝双向迁移）；`exp7 EF=2.6670`（`plan14 EF=2.823`）；
    - **自然多流派破冰**：亭子占比直降 `34.8% → 28.6%`（训练期低至 `25.1%`）、`Build II` 彻底摆脱 100% 僵化（贪心 `0%–56%` 按图自适配）、**`plan11`（Map 11 五升级图）在 `50M` 即于 0-sim 贪心自然点出 `SponII=6.2%`**（训练期全图 `SponII=11%–22%`）；对阵 `Arkos 1.8 Omni 3B` 同阶段 `50M` 较 v1 净胜 **`+3.02 VP`（`10maps`） / `+2.00 VP`（`exp7`）** 并已拿下首胜！
- **Phase 3（🚀 Stage 1 `0 → 300M` 已于 `2026-12-15 11:01` 圆满收官；Stage 2 `300M → 2.2B` 已零停机接续巡航，`PID=69902`！）**：
  - ✅ **Stage 1（`0 → 300M` 纯同图 17 家族均衡从零训练，`3h14m`，均速 `25,737 L_dec/s`，`cg=146,240/0`，`trunc=0`）里程碑演化（本地 RX 9070 0-sim 贪心实测）**：
    - **`50M`（单图 `2M`）**：`25maps EF=2.661`（`T=46.1`, `Pav=28.6%`）；`#20 plan5a=5.27% / 25maps=16.60%`；vs `Omni 3B` `-58.60 VP (10m) / -52.40 VP (exp7)`；
    - **`150M`（单图 `6M`）**：`25maps EF=2.889`（`T=41.8`, `Pav=19.6%`）；`#20 plan5a=27.93% (KL=0.316) / 25maps=21.68%`；vs `Omni 3B` **`-51.93 VP / -42.19 VP (4W-66L)`**；
    - **`300M`（单图 `12M`）**：**`25maps EF=3.0605`（`T=39.4`, `Pav=19.4%`, `orig8=3.047 / alt8=3.019 / exp7=3.065`, `plana=3.557`）**；**`#20 plan5a=65.43% (KL=1.617, 提议 B 的 14×!) / 25maps=30.27%`**，四专家开局共治（`[0.197, 0.267, 0.267, 0.269]`）；vs `Omni 3B` **`-43.58 VP (+15.02 VP) / -36.19 VP (+16.21 VP)`**；
  - ✅ **300M 首份全 25 图强度校准矩阵（`1,000` 局 vs 17 家族均衡场，`calib_25maps_300M.json`）**：
    - **Tier S**：`#1 plana (87.5% / +34.23 VP / EF 3.625)`、`#2 map0 (70.0% / +13.95 VP / EF 3.306)`；
    - **Tier A**：`#3 plan3 (+4.95)`、`#4 plan7 (+2.98)`、`#5 plan7a (+2.48)`、`#6 plan14 (+1.60 / 57.5% / EF 3.089)`；
    - **Tier B（核心竞技带）**：`plan10 / plan8a / plant1 / plan2a / plan2 / plan4a / plan3a / plan8 / plan6 / plan1a / plan4`（`EF 2.84–3.09`）；
    - **Tier C（高复杂机制成长中）**：`plan9 / plan6a / plan5 / plan12 / plan1 / plan5a / plan13 / plan11`（`plan11` 已自然激活贪心 `Sp2=2.5%`）；8 对双生图 `1..8 ↔ 1a..8a` 多数 `|ΔEF| <= 0.06` 高度对齐！
  - 🚀 **Stage 2（`300M → 2.2B`，`11:02` 启动，预计在 `2026-12-16 06:27` 24h 节点前推至 `~1.6B–1.7B`）**：
    - 配置：`--resume latest.pt`、`60%` 同图 + `20%` 异图（`--asym-selfplay-prob 0.25`）+ `20%` PFSP 历史联盟（`--pool-fraction 0.20 --pool-start-decisions 300M`）、`schedule=3.0B`、`upg_rkl: 0.04→0 (1000M)`、`w2_1w: 0.05→0 (400M)`；
    - 实测稳态：**`20,610 L_dec/s` 均值**（`19.8k–21.4k`，稳守 `>= 20k` 红线，`cg=163,264/0`，`trunc=0`，`moe=[0.250, 0.253, 0.248, 0.249]`，`row_ent=0.329`）；
    - ✅ **`600M`（单图仅 `24M`，本地 RX 9070 实测）**：**全 25 图 0-sim 贪心均 `EF=3.1868`（`T=38.22`, `Pav=17.7%`, `trunc=0`）**，`orig8=3.201 / alt8=3.170 / exp7=3.128`（`plana=3.510 Sp2=6.2%`, `plan3=3.430`, `plan6=3.423`, `plan14=3.356`, `plan11=3.125 upg_sum=3.50`）；`#20` `25maps=28.52% / plan5a=24.80%`；**vs `Arkos 1.8 Omni 3B`：`exp7` 胜率飙升至 `13.6% (9W-1D-60L)` / `-21.30 VP (+14.89 VP!)`（`EF=3.078`），`10maps` 收窄至 `-35.40 VP (+8.18 VP)`（`EF=2.990`）！**
    - ✅ **`1.0B`（单图仅 `40M`，`2026-12-15 20:46` 达成并全量回传 NTFS；`upg_rkl` 归零进入 100% 纯胜负段）**：
      - 运行健康：`dec_s_e2e=20,485 dec/s`、`n_trunc=0`、`cg_fb=0 (390,784 hits)`、`moe=[0.252, 0.251, 0.245, 0.253]`、`row_ent=0.345`；
      - **全 25 图 0-sim 贪心（`400g`, `trunc=0`, `g23_audit_1000M.json`）**：**均 `EF=3.2049`（`VP=+7.26, T=38.04, Pav=17.9%`）**，`alt8=3.263 / orig8=3.169 / exp7=3.095`（`plana=3.620`, `plan7a=3.527`, `plan10=3.410`, `plan2a=3.390`, `plan3a=3.383`, `map0=3.374`）；**`plan11`（Map 11 五升级图）0-sim 贪心自然点出 `SponII=18.8%`（`EF=3.245`, `upg=[1.0, 0.188, 1.0, 1.0, 0.188]`）**；
      - **`#20` 多流派门禁持续保持**：`25maps any_top1_disagree=20.12% (KL=0.539)`、`plan5a=14.65%`、`row_ent=0.327`；
      - **vs `Arkos 1.8 Omni 3B` 再次大幅跃升**：**`exp7` 胜率再翻倍至 `25.7% (18W-52L)` / `-20.00 VP`（`EF=3.145`）**，**`10maps` 胜率近翻倍至 `11.0% (11W-89L)` / `-33.58 VP`（`EF=3.014`, `Pav=12.7%`）**；
      - **1,000 局全 25 图强度再标定（`calib_25maps_1000M.json`）**：`#1 plana (+54.52 / 85.0% / Sp2=7.5%)`、`#2 map0 (+28.93 / 77.5% / EF=3.343)`、`#3 plan7 (+0.53 / 62.5% / EF=3.384)`、`#4 plan10 (+0.53 / 57.5% / EF=3.200)`、`#5 plan2a`、`#6 plan2`、`#7 plan6`、`#8 plan8a`、`#9 plan7a`、`#10 plan3`；`plan11` 异图实战 `Sp2=12.5%`。
    - ✅ **`1.5B`（单图仅 `60M`，`2026-12-16 03:39` 全精度 FP32+BF16 双备份至 NTFS；三方深度行为解剖 `eval_3way_20_15b_1b_vs_18_1b.json` + `g23_audit_1500M.json`）**：
      - **全 25 图 0-sim 贪心（`400g`, `trunc=0`）**：**均 `EF=3.3772`（`VP=+9.44, T=36.67, Pav=17.2%, SponII=81.0%`）**，`alt8=3.437 / orig8=3.370 / exp7=3.172`（`plana EF=4.166 / T=30.8`, `plan2a=3.677`, `plan3=3.653`, `map0=3.600`, `plan7a=3.574`）；`plan11` 五升级自然共存 **`Build II 56.2% + SponII 93.8%`（`upg_sum=4.44`）**；`#20` 四专家 `EARLY_ALL` 策略分歧翻三倍至 **`15.04%`（`25maps BUILD 24.22%`）**；
      - **三方配对实测（`seed=20261209`, 590 局）**：`2.0 1.5B vs 2.0 1.0B` 暴胜 **`70.0% / +10.69 VP (10m)`、`65.0% / +9.43 VP (orig8)`、`61.4% / +8.01 VP (exp7)`**；**`2.0 1.5B vs 1.8 10map 1B` 在 `exp7` 正式反超 `52.9% / +2.11 VP (EF 3.519 vs 3.448)`**，`10maps` 追至 `31.5% / -15.68 VP`（已在 `plan3a 70%`、`plan1a 60%` 反超）；vs `1.8 Omni 3B` 飙升至 **`exp7 39.3% (-7.23 VP, +12.8 VP!)` / `10maps 19.0% (-22.71 VP, +10.9 VP!)`**；
      - **核心行为解剖**：`2.0 1.5B` 进化出“二盾升级（80–94%）+ `SponII`（81–90%）+ 高频捐献（`3.7–3.9` 次/局）”强保护流，但 **`Build II` 在 `1.20B → 1.56B` 持续低迷（训练均 `5.7–8.1%`，剔除 `plan11` 五升后其余 24 图仅 `~2.3%`；贪心全 25 图 `0.70%`、`plan13` 仅 `0.23%`）**，导致 `T10→T20` 吸引力落后 `1.8` `-12 ~ -17.5`（在 `plana / map0 / plan2a / plan4a / plan5a / plan13` 吃亏）——**确认 Stage 3 换新 A100 时开启双机制互补保活接回 `Build II` 双修！**
    - 后续自动节点：**`~05:25`（24h 截止 `2026-12-16 06:27` 前 1h 强制优雅暂停并全量备份 `latest.pt` + 最终里程碑至 NTFS）**。
    - **Stage 3 长程调度定稿（`2026-12-16 04:41` 双对话交叉复核拍板：`3.0B` 看曲线决定加码 `5–6B`，最终冲至 `~10B`，纯自博弈无陪练）**：
      - 本台 A100 在 `05:25` 预计跑至 `~1.64B`（全程 `lr=3.5e-4` 未退火、`ent_coef` 仅缓降至 `~0.0114`，零损耗）；
      - **`1.10B` 深度诊断（`ema_latest_1100M_bf16.pt`）**：`upg_rkl` 在 `1.0B` 归零后仅 `100M`，二盾自发破锁（`P(worker)=68.6%`, `36:13`，按早晚/领先落后自动切换，四 MoE 专家分化为 `E1=98.7%` 开人 vs `E2=32.0%` 升级），`Sponsors II` 纯胜负自然涌现至 `24%` 贪心 / `33%` 训练，`1.10B vs 1.00B` `60.0% WR / +6.1 VP / EF 3.347 vs 3.173`。
      - **Stage 3（`~1.64B+` 新 A100 续跑）双机制互补保活定稿（`arkos20-25map @ 071ddb6`，零新代码、全线单测就绪）**：
        1. **无掩码梯度破锁**：**`--upg-rkl-coef 0.030 --upg-rkl-anneal-start-m 6500 --upg-rkl-anneal-end-m 8000`**——在全部无掩码升级帧（含 `Frame::Upgrade` 与 `Frame::UpgradeOrWorker`，补齐第 1–2 升早开建二盲区，且代数严格保证 `∂/∂z_worker === 0.0`）提供非衰减线性回复力 `c·(p - 1/K)`，打破 1-opt 掩码的升级选择头零梯度死锁；
        2. **续局手感保底**：**`--upg-explore-prob 0.08 --upg-explore-anneal-start-m 6500 --upg-explore-anneal-end-m 8000`**——全对称无状态纯升级保活掩码（`lcm(2,3,4,5)=60`，严格排除二盾帧、零 CPU-GPU 同步、零奖励塑形、PPO ratio 严格 `1.0`），确保 `Build II` 全程多建操作熟练度不退化；
        3. **WSD 纯净收官**：放宽 **`--schedule-decisions 10000000000`**（`lr=3.5e-4` 恒定至 `7.0B`，纯自博弈不引入外部陪练），两项保活于 `6.5B → 8.0B` 同步线性退火归零，留足 **`8.0B → 10.0B`（`2.0B` 步）100% 无掩码无正则纯净收官**（全 25 图均 `400M`/图）；
        4. **`+25M`（~20 分钟）快速证伪与微调守卫**：Stage 3 启动跑满 `+25M` 立刻核验**非 `plan11` 24 图无掩码 `Build II`** 稳回 **`5%–12%`**（且 `#1/#2` 早期 `Build II` 复活）、二盾动态切换与 `EF` 不受损；若 `0.030` 略弱（`< 5%`）即时微调至 `0.035–0.045`；
        5. **`3.0B` 里程碑双向判据**：若 `plana / plan13 / map0` 的贪心 `Build II` 已自然抬头（如 `>= 25%–35%`），保持纯自博弈按 WSD 推进（并可评估提前温和下调保活系数）；若到 `3.0B` 仍卡死且 `10maps` 显著落后 `Arkos 1.8`，再请示用户是否短时混入 `5%–10%` 冻结 `Arkos 1.8 Pro 1B` 破局。

### 7.2 已拍板决策记录（用户于 `2026-12-15 05:56` 确认并授权自主推进）
1. **A1（前置多流派路由）**：✅ **纯无标签隐式 Policy MoE 路由**前置注入 `hex_gnn`（`actor_cells`）+ `policy_trunk` `_ResBlock`（辅以互信息特化正则 + 退火 `upg_rkl` + 轻 `W2@1w`）。
2. **A2（`T2-6` 并入节奏）**：✅ **两波消融严守 `>= 20k L_dec/s`**——Wave 1 (`count_set` + `v19` + MoE + `inc_aux` + `CUDAGraph`) 与 Wave 2 (`M5-Large 41.97M` + 21-Token 双向 `CrossEntityBridge`) 均已落地并大幅超出 `20k` 红线（实测 `25.4k–31.2k L_dec/s`）。
3. **A3（算力分工）**：✅ **单卡极致提速优先**，Colab **A100** 专职长程底座训练（`24h` 限制前自动增量回传 NTFS），本地 **RX 9070** 专职里程碑门禁审计、25 图强度标定、`V_obs` 拟合与对标评测（零风险协同）。

---

## 八、关键实证产物索引与严守红线

### 8.1 SHA256 校验落盘产物索引
- **`Arkos 1.8` 官方模型注册表（✅ `17/17` 全部发布，含 `10/10` 专精与 100,000 局校准矩阵）**：`f:\ark nova ai\models\arkos-1.8\MANIFEST.json` & `MODEL_CARD.md`（矩阵：`specialist_calibration_matrix_v2.json`、`eval_spec_vs_map0_3b.json` 已双备份至规范 NTFS 目录）
- **L4 `MacroSearch v4.3`（消融 + 组合 + 神圣 Holdout `20261209`）**：`f:\ark nova ai\research\opt_pipeline\results\l4_v43\l4_v43_backup_manifest.json`
- **Track #3 `Vrank-M4` 离线证伪（5 折 CV）**：`f:\ark nova ai\research\opt_pipeline\results\a100_r2\track3_vrank\c1_diag\diag_c1_offline_summary.json`
- **Track #4 `E_S_A2`（57% WR / Split-Det `+3.01 VP`）**：`f:\ark nova ai\research\opt_pipeline\results\a100_r2\track4_pilot\oracle_gate\oracle_gate_summary.json`
- **`M4-Free5`（`G-Pilot` + `-6.3 VP` 断层探针）**：`f:\ark nova ai\research\opt_pipeline\results\a100_r2\free5\g_pilot\supp_diag.json`
- **`Arkos 1.8 Pro 1B × v4.3` 锚点（提议 A2，含 `EF`）**：`f:\ark nova ai\research\opt_pipeline\results\a100_r2\arkos18_proposal_a\`
- **`Arkos 2.0` `style_film_pol` 定案验证（提议 B，`B-1/B-2/B-3`）**：`f:\ark nova ai\research\opt_pipeline\results\a100_r2\arkos20_proposal_b\b2_falsification_summary.json`

### 8.2 严守工程与科研红线
- 严禁修改冻结 Python Oracle（`python-marine-draft-20261114` 37 文件）；
- 严禁将留出集种子 `20261209 / 20261219 / 20262000` 用于训练或调参；
- 严禁触碰外部服务端口 `8787 / 18793` 与无关进程；
- 本地严格遵守 [RESOURCE_COOP.md](file:///f:/ark%20nova%20ai/RESOURCE_COOP.md)（`CARGO_BUILD_JOBS=12`、`.coop_locks/gpu_heavy.lock`、`nice -n 10`、`MemAvailable >= 4.0 GiB`、`TORCHINDUCTOR_COMPILE_THREADS=4`、`MALLOC_ARENA_MAX=2`）。
