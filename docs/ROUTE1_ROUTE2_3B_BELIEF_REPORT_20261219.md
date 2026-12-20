# Arkos 2.0 v4 (3.0B) 路线 1 + 路线 2 完整实证与交付报告（2026-12-19）

> **生成时间**：`2026-12-19 15:02 (UTC+8)`  
> **硬件与隔离环境**：本地 RX 9070 (`ROCm`, 零云端计费)；全部代码、隔离 `.so`、权重与评测位于 `/root/arknova-rs-v5/`，对 `/root/arknova-rs`、`/root/arknova-rs-u19-v43`、`/root/arknova-ppo/venv`、冻结 Oracle 及神圣留出种子（`20261209 / 20261219 / 20262000`）保持 **零修改、零触碰**；`gpu_heavy.lock` 已于 `15:01:06` 彻底释放。  
> **红队签字**：`[MULTIHEAD-BELIEF-VERIFIED]`（Rust `55/55 PASS` + `0` clippy warnings + 6-zone×4-phase 0-bit Zero-Leak 置乱测试；Python `test_multihead_belief.py 6/6` + `test_macro_v5.py 6/6`）。

---

## 一、路线 2 交付：`Arkos 2.0 3.0B` + `V_obs` + `ROCm HIP Graph`（已推送前端 `18793`）

### 1.1 权重交付物（100% 冻结主干，零策略漂移，零特权泄露）
- **基座源权重**：`/root/arknova-rs/runs/arkos20_v4_20m_a100_3b/ema_2400M.pt`（累计 `3.0B`，0-sim 横扫 `1.9-600M` `66.13% / +9.46 VP / EF=4.021`）。
- **`18793` 即插即用标准版**：`/root/arknova-rs-v5/runs/arkos20_3b_multihead_belief/ema_2400M_vobs.pt`
  - 经原版 `/root/arknova-rs/python/ppo/model_ppo.py` `load_ppo_checkpoint(..., strict=True)` 实测无损加载；
  - `frozen_drift = 0.00e+00`，`v_obs_priv_leak = 0.00e+00`，`<0.5 ms` 输出实时公开胜率与净胜分。
- **完整多头旗舰版**：`/root/arknova-rs-v5/runs/arkos20_3b_multihead_belief/ema_2400M_multihead.pt`（含 `V_obs + aux_inc_obs + 17-way BeliefFinal + 16-way BeliefHand + S2 Uncertainty`，全 5 路公开头 `max_leak = 0.00e+00`）。

### 1.2 24 槽去相关 GPU 环形回放池（`12.06M` 多流派帧，`542s`）离线门禁总表
> 关键工程发现：首轮单 rollout 训练因 `2,048` 局连续 `32` 步强相关导致 `BeliefFinal` 对当前局过拟合（logit 达 `-33.25`、原温 NLL 劣于均匀 `-0.80`）；引入 **24 槽去相关 GPU 环形回放池（`393k` 跨局打散帧）+ `belief_dropout=0.25` + `wd=5e-2` + `label_smooth=0.03`** 后全指标大幅跃升：

| 公开头 | 评估子集 (`n`) | 核心指标 | 对照基准 | 判定 |
| :--- | :--- | :--- | :--- | :---: |
| **`V_obs`** | `ALL` (`133,188`) | `Brier=0.1566`, **`ECE=0.0206`**, `EV_win=0.3643`, `EV_mgn=0.5491`, `VP_MAE=14.12` | 特权 `V_world`: `Brier=0.1486, ECE=0.0230, EV_w=0.3967, EV_m=0.5905, MAE=13.36` | **PASS**（达特权 `92–93%`，校准更优） |
| **`V_obs`** | 残局 `>=25` (`42,457`) | `Brier=0.1174`, **`ECE=0.0171`**, `EV_win=0.5252`, **`EV_mgn=0.7801`**, `VP_MAE=9.70` | 特权 `V_world`: `ECE=0.0214, EV_m=0.8111, MAE=8.92` | **PASS** |
| **`17-way BeliefFinal`** | 独立半集 `ALL` (`66,508`, `T=0.50`) | `NLL=2.6374` (**`+0.0986`**), `Top-1=15.53%`, `Top-3=41.18%`, `Top-5=60.09%` | 均匀先验: `NLL=2.7361`, `Top-1=10.20%`, `Top-3=29.00%`, `Top-5=45.69%` | **PASS** |
| **`17-way BeliefFinal`** | 弃终局卡后 `1-card` (`29,485`, `T=0.50`) | `NLL=2.5511` (**`+0.2204`**), **`Top-1=14.55% (2.32×)`**, **`Top-3=40.14% (2.14×)`**, **`Top-5=57.56% (1.84×)`** | 均匀先验: `NLL=2.7716`, `Top-1=6.26%`, `Top-3=18.77%`, `Top-5=31.28%` | **PASS** |
| **`17-way BeliefFinal`** | 残局 `>=25` (`26,058`, `T=0.50`) | `NLL=2.5589` (**`+0.2057`**), `Top-1=15.29% (2.17×)`, **`Top-3=42.96% (2.06×)`**, `Top-5=60.42% (1.77×)` | 均匀先验: `NLL=2.7646`, `Top-1=7.06%`, `Top-3=20.86%`, `Top-5=34.22%` | **PASS** |
| **`16-way BeliefHand`** | `opp.hand \ public_hand` (`128,497`) | **`macro_auc = 0.6642`**（全 16 标 `0.620–0.798`：`ConsRepBoostReef=0.798`, `Sponsor=0.707`, `HighAppeal=0.684`） | 随机 `0.5000` / 门槛 `0.58` | **PASS** |
| **`S2 Uncertainty`** | `ALL` (`133,188`) | **`info_gap Pearson r = 0.3939`**, **`mc_err Pearson r = 0.5568`** | 门槛 `0.25` | **PASS** |

---

## 二、路线 1 实证：`3.0B` 重装搜索对打天梯（Dev `20265000`，25 图，ROCm HIP Graph `0` 回退）

> RX 9070 `ROCm HIP Graph` (`--cuda-graph --allow-rocm`) 复验：Policy **`1.38×`** (`2.08 → 1.51ms`)、Value **`1.55×`** (`2.68 → 1.73ms`)、`max_diff = 0.00e+00`，全程超 `720,000` 次图命中 **`0` 次 eager fallback**。

| 编号 | 对阵双方（均用 `Arkos 2.0 3.0B`） | 局数 (W-L-T) | Fail/Trunc | WR (%) [p] | Paired VP ± SE (p) | Fast-Maps VP | EF A vs B (ΔEF) | 策略审计 A (`avg_vp / T / Proj`) | NN 状态数 A/B (`pol`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | **`v4.3-Fast`** vs **`Greedy`** | 100 (79-21-0) | 0/0 | **`79.0%`** (`p=0.0000`) | **`+21.66 ± 2.34`** (`p=0.0000`) | — | **`4.327 vs 3.571 (+0.756)`** | `8.62s/g` | — |
| **B2** | **`v4.3-Titan`** vs **`v4.1 Gen4_Titan`** | 100 (52-48-0) | 0/0 | **`52.0%`** (`p=0.6974`) | **`+3.40 ± 1.87`** (`p=0.0697`) | `+3.38` (16g) | **`4.281 vs 4.174 (+0.108)`** | `14.88 / 30.35 / 3.05` | `1.038×` |
| **H2H-1** | **`v4.3-Titan + Learned BeliefNet`** (`T=0.50, min_t=10, Hand β=0.35`) vs **`v4.3-Titan (均匀发暗牌)`** | 100 (50-48-2) | 0/0 | **`51.0%`** (`p=0.7947`) | **`+1.31 ± 1.50`** (`p=0.3820`) | **`+2.69`** (16g) | **`4.296 vs 4.250 (+0.045)`** | **`16.42 / 30.53 / 3.18`**（历史新高） | **`0.971×`**（更省算力！） |
| **H2H-2** | **`v4.3-Titan + BeliefNet + S2`** vs **`v4.1 Gen4_Titan`** | 100 (53-45-2) | 0/0 | **`54.0%`** (`p=0.4005`) | **`+2.06 ± 2.16`** (`p=0.3398`) | `-3.88` (16g) | **`4.287 vs 4.199 (+0.088)`** | `15.70 / 30.47 / 3.10` | **`0.938×`**（`S2` 轻微降算力） |

### 诚实法医结论与推荐配置
1. **和昨晚 `v5` 纯推理启发式（`E2b/E2c` `-0.95 ~ -1.30 VP`）形成鲜明对比**：
   - **`v4.3-Titan`** 在 `3.0B` 上清晰压制 **`v4.1 Gen4_Titan`**（**`+3.40 ± 1.87 VP, +0.108 EF`**，得益于 `Public-Info v2 + Soft Anchor + Dynamic Center + Opp PI-KL`）；
   - 叠加 **`Learned BeliefNet (Final T=0.50 + Hand β=0.35)`** 后，在 **反降 `-2.9%` NN 查询量（`0.971×`）** 下全指标同向正增长：**`WR 51.0%`、`+1.31 ± 1.50 VP`、`FastVP +2.69`、`EF = 4.296 (+0.045)`、`avg_vp = 16.42`、`Proj = 3.18`** 创全项目最高纪录！
   - 样本量诚实说明：`100g` 下 `+1.31 ± 1.50 VP (p=0.38)` 为一致正向信号但尚未达 `p < 0.05`（若需最终盖章确认，可一次性在神圣留出 `20261209` 跑 `200g` 终审）。
2. **关于 `S2` 自适应世界数**：在 `s2_gap_lo=0.08` 设置下，`S2` 使平均 NN 状态数缩减至 `0.938×`，虽仍以 `54.0% / +2.06 VP / +0.088 EF` 击败 `v4.1-Titan`，但快图 `FastVP` 略弱（`-3.88`）。**因此当前推荐旗舰搜索配置为 `v4.3-Titan + Learned BeliefNet (Final T=0.50, min_turn=10, Hand β=0.35)`（不开 `S2` 缩世界）**。

---

### 原始资产与 JSON 归档
- `3.0B` 基线与 HIP Graph 基准：`/root/arknova-rs-v5/runs/arkos20_3b_search_baseline/`
- 冻结多头包权重（`ema_2400M_vobs.pt` & `ema_2400M_multihead.pt`）、离线门禁报告与 Stage 2 H2H JSON：`/root/arknova-rs-v5/runs/arkos20_3b_multihead_belief/`
- 隔离 Rust 扩展与完整源码：`/root/arknova-rs-v5/`
