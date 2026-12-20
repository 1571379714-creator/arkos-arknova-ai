# Arkos ——《方舟动物园》（Ark Nova）高性能 Rust + PyTorch 强化学习与零泄漏搜索系统

[双语首页 README](README.md) | **中文完整评测详版（`Arkos 2.0` & `Arkos 1.9 Universal`）**

**Arkos** 是一套面向桌游《方舟动物园》（**Ark Nova**，涵盖基础版 Base 与海洋世界扩展 Marine Worlds、**2–4 人全人数**、**全 25 张地图**）的高性能 AI 训练与搜索系统，包含：
- **位级一致的 Rust 规则引擎**（`arknova-rs`，与冻结 Python 规则基准严格 `0.0-diff` Parity，已合入 4 处 Web 引擎 Parity 补丁，`cargo test 66/66` 全绿）；
- **双旗舰神经网络模型家族**：
  - **`Arkos 2.0`（`M5-v4-20M`, `4.5B + CRN-RGSC`）**：单文件统御 **2P 海洋世界轮抽全 25 张地图**（含对称/异图及任意推广卡），内置零泄漏 `V_obs` (`ECE=1.43%`) 与 **`Learned BeliefNet V1`**（`17-way BeliefFinal T=0.80` + `16-way BeliefHand`）；
  - **`Arkos 1.9 Universal`（`600M`）**：单文件覆盖 **2P / 3P / 4P × 基础版 & 海洋世界（轮抽/非轮抽/和平）× 全 25 张地图**；
- **严格零信息泄漏的公共信息决定化搜索器**（**`MacroSearch v4.3 + Learned BeliefNet V1`** 与多人通用版 **`v4.3-MP`**）。

> **在线试玩（纯静态 GitHub Pages · WASM 离线版）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(去联机纯静态 WebAssembly 网页版，免下载权重、秒开全 25 图基础/海洋与内置启发式 AI；本地满血 `Arkos 2.0 4.5B + BeliefNet V1` & `1.9 Universal` 图形界面见 [`web-18793/`](web-18793/)。)*

> **预训练模型权重（`.pt`）下载**：所有正式发布权重均托管在 [GitHub Releases](https://github.com/1571379714-creator/arkos-arknova-ai/releases)。

---

## 一、核心评估口径说明

本项目全部留出集（Held-out）验收评测均严格执行以下标准：
- **零泄密与零截断**：使用神圣留出种子（`20262000` / `20261209`），要求 **`fail = 0, trunc = 0`**；
- **严格零暗信息泄漏**：外部对弈与根节点评估严格使用独立校准的公共观测价值头 **`V_obs`** 与信念网 **`BeliefNet V1`**（`frozen_drift = 0.0`, `max_leak = 0.0`）；搜索树内部仅对经 6-zone × 4-phase 公开信息合法重采样后的假设世界使用 `V_world`（经 Rust 0-bit 泄露单测锁死）；
- **统一效率指标 `EF`**：除胜率 `WR`、配对净胜分 `ΔVP`、单人回合数 `T` 外，全程汇报得分效率：
  $$\mathrm{EF} = \frac{\mathrm{VP} + 114}{T}$$

---

## 二、`Arkos 2.0`（`M5-v4-20M`, `4.5B + CRN-RGSC` · 2P 海洋轮抽全 25 图终极旗舰）

### 2.1 架构、训练血统与官方权重
- **架构（`M5-v4-20M`, `20.03M` 统一 Dense 参数）**：`v18 + v19` 17 家族地图特征编码、`128d` `CountSet (16+4)` 卡牌塔、`64d × 2L` 3-hop HexGNN、`1024×4` 策略主干 / `640×3` 价值主干、标量 MSE 价值头 + 12 个无偏持续收益辅助头。
- **四阶段锻造历程**：
  1. **Stage 1（多流派在线蒸馏）**：融合 `P1_no_sp / P2_no_bu / P3_no_as` 多样化流派教师蒸馏至统一 25 图底座（`distill_0M`）；
  2. **Stage 2（`0 → 3.0B` PPO + PFSP）**：本地 `0 → 600M` + 云端 A100 `600M → 3.0B`（均速 `40,885 dec/s`, `nan=0, trunc=0, cg_fb=0`）；
  3. **Stage 3（`3.0B → 4.5B` + `CRN-RGSC 70/30`）**：70% Turn-0 完整局 + 30% 中残局高后悔帧（`turn 12–30`）确定性 Re-Det 重开强化，突破纯 PPO 对数缩放曲线；
  4. **Stage 4（M0 冻结多头校准）**：100% 冻结 `4.5B` 策略与主干（`frozen_drift = 0.0`），以 `12.06M` 帧校准同分布 `V_obs` 与 `Learned BeliefNet V1`（`max_leak = 0.0`）。

| 官方型号 | 文件名 | 大小 | `SHA256` | 核心特性 |
| :--- | :--- | :---: | :--- | :--- |
| **Arkos 2.0 4.5B Multi-Head（推荐旗舰）** | `arkos_2.0_4.5b_multihead.pt` | `105.22 MiB` | `27e47a526ba0c43d402d8f3cdb8afb1d2da08acceb840ca528df1a8e651a243a` | 单文件全能：`4.5B` 策略 + `V_world` + `V_obs (ECE=1.43%)` + `BeliefNet V1 (T=0.80)` |
| **Arkos 2.0 4.5B V_obs（精简兼容）** | `arkos_2.0_4.5b_vobs.pt` | `96.12 MiB` | `0951e10f8be82d45fa3f290c592a7d702350ff4060a55c328946d7115bcac3f` | 仅含 `Policy + V_world + V_obs`（不含 BeliefNet 权重） |

### 2.2 官方保留测试集 Holdout `20262000` 一次性终验（`5 × 5,000g = 25,000g`, `200g/图`, 0-sim Greedy, `fail=0, trunc=0`）

| 对阵（Holdout `20262000`, 全 25 图各 200g） | 战绩 `W-L-T` | 胜率 `WR ± SE (p)` | 配对 `ΔVP ± SE (t)` | `T / EF` | 分簇 `S10 / B7 / H1 / D7` | 胜图 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4.5B` vs `Arkos 1.9 Universal 600M`** | `3431-1545-24` | **`68.86% ± 0.63%`** (`1.3e-199`) | **`+11.24 ± 0.31`** (`+36.33`) | `32.11` / **`4.079`** | `+13.02 / +10.07 / +6.73 / +10.50` | **`25/25`** |
| **`4.5B` vs `Arkos 2.0 3.0B`（直面）** | `2616-2346-38` | **`52.70% ± 0.62%`** (`1.45e-5`) | **`+1.60 ± 0.31`** (`+5.19`) | **`31.95`** / `3.938` | `+2.32 / +1.11 / -0.53 / +1.36` | **`22/25`** |
| **`4.5B` vs `ema_600M`** | `3176-1800-24` | **`63.76% ± 0.62%`** (`4.0e-108`) | **`+7.17 ± 0.29`** (`+24.32`) | `32.13` / `4.005` | `+8.17 / +6.25 / +8.22 / +6.51` | **`25/25`** |
| **`4.5B` vs `T0 P1_no_sp`** | `3269-1690-41` | **`65.79% ± 0.65%`** (`1.1e-131`) | **`+9.02 ± 0.32`** (`+28.37`) | `32.33` / `4.028` | `+10.65 / +7.67 / +5.42 / +8.54` | **`25/25`** |
| **`4.5B` vs `T1 P2_no_bu`** | `3298-1668-34` | **`66.30% ± 0.63%`** (`2.4e-148`) | **`+8.49 ± 0.30`** (`+28.62`) | `32.33` / `3.990` | `+7.99 / +8.80 / +5.63 / +9.31` | **`25/25`** |

### 2.3 多头零泄漏校准与搜索 `2.6×` 放大验证（详见 [`docs/M0_M1_M2_RESULTS_REPORT_20261220.md`](docs/M0_M1_M2_RESULTS_REPORT_20261220.md)）
- **`V_obs` 校准**：全阶段 **`ECE = 0.0143`**（较 `3.0B` `0.0206` 大降 `30.6%`），`Brier = 0.1616`，`max_leak = 0.0`。
- **`BeliefFinal`（17-way 终局计分卡推断, `post_discard`, `T = 0.80`）**：**`NLL gain = +0.3309`**（较 `3.0B` `+0.220` 暴涨 `+50%`）、`Top-1 = 18.08% (2.89×)`、`Top-3 = 44.88% (2.39×)`、`Top-5 = 63.07% (2.02×)`。
- **`BeliefHand`（16-way 手牌推断）**：`macro_auc = 0.6741`；**`S2 Uncertainty`**：`info_gap r = 0.4353`。
- **`MacroSearch v4.3-Fast` 搜索对打（`100g`, 25 图, Dev `20265000`）**：`4.5B` 对 `3.0B` 录得 **`60W-39L-1T`（`60.5%`, `p = 0.034`）、`+3.77 ± 2.18 VP`（快图 `+8.38 VP`，相对 0-sim `+1.45 VP` 放大 `2.6×`）、`EF = 4.256 vs 4.126 (+0.1295)`**。
- **推荐上线搜索配置**：`v4.3-Fast` 或 `v4.3-Titan` + **`--use-learned-belief --belief-final-temp 0.80 --belief-final-min-turn 10 --belief-hand-beta 0.35 --opp-intent-beta 0.0`**（`s2_adaptive_worlds=False`）。

---

## 三、`Arkos 1.9 Universal 600M`（全人数 / 全规则 / 全 25 图通用旗舰）

**`Arkos 1.9 Universal 600M`**（[Release 下载](https://github.com/1571379714-creator/arkos-arknova-ai/releases/tag/arkos-1.9-universal)，`SHA256`: `a3c7a73d45f8e1f2ef9c9b4f9cc2087ad75c2fd8d698dceaf90980be9ee39baa`）以单个 `18.73M` 权重覆盖 **2P / 3P / 4P × 基础版 / 海洋世界（轮抽 & 非轮抽 & 和平）× 全 25 张地图**，在本地 Web UI 中自动承接除“2P 海洋轮抽标准局”外的全部房间模式。

### 留出集全量验收战绩（`seed=20261209`, 0-sim Greedy, 对阵前代 `1.6 Universal`, 8 套模式共 264 局）

| 测试模式 | 局数 | `1.9 Universal` 首名胜率 | 平均名次 | 配对净胜 `ΔVP` | `1.9` vs `1.6` 均分 `VP` | 得分效率 `EF` (`1.9` vs `1.6`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **2P 海洋轮抽（老 10 图）** | 24 | **`100.0%`** | `1.00` | **`+36.50`** | `+20.9` vs `-15.6` | **`4.10`** vs `2.96` |
| **2P 海洋轮抽（新扩 7 图）** | 24 | **`95.8%`** | `1.04` | **`+44.38`** | `+23.7` vs `-20.7` | **`3.95`** vs `2.64` |
| **2P 海洋非轮抽（全 25 图）** | 24 | **`95.8%`** | `1.04` | **`+35.13`** | `+20.0` vs `-15.1` | **`3.82`** vs `2.78` |
| **2P 基础版（全 25 图）** | 24 | **`100.0%`** | `1.00` | **`+66.29`** | `+17.2` vs `-49.1` | **`4.07`** vs `1.98` |
| **3P 海洋轮抽（全 25 图）** | 36 | **`88.9%`** | `1.14` | **`+40.93`** | `+19.7` vs `-21.2` | **`4.21`** vs `2.88` |
| **3P 基础版（全 25 图）** | 36 | **`100.0%`** | `1.00` | **`+58.53`** | `+15.9` vs `-42.6` | **`4.02`** vs `2.18` |
| **4P 海洋轮抽（全 25 图）** | 48 | **`86.5%`** | `1.14` | **`+40.12`** | `+19.5` vs `-20.6` | **`4.24`** vs `2.93` |
| **4P 基础版（全 25 图）** | 48 | **`97.9%`** | `1.02` | **`+64.54`** | `+16.6` vs `-48.0` | **`4.15`** vs `2.07` |

- **叠加 `MacroSearch v4.3-MP`（对阵 0-sim Greedy）**：2P **`100.0% (EF 4.56)`**、3P **`72.2% (EF 4.55)`**、4P **`58.3% (EF 4.34)`**。

---

## 四、本地下载运行与第三方引擎对战

### 1. 一键启动完整本地 Web UI（跨平台 Linux / macOS / Windows，CUDA / ROCm / CPU）
```bash
git clone https://github.com/1571379714-creator/arkos-arknova-ai.git
cd arkos-arknova-ai
pip install torch numpy

# 自动从 Releases 下载并校验 Arkos 2.0 (4.5B) + 1.9 Universal，编译 Rust/Go/前端，打开 http://127.0.0.1:18793/play
python scripts/play_local.py --device auto --port 18793 --build
```

### 2. 极简终端人机 / 跨模型对战（免 Go、免 Node）
```bash
cd arknova-rs && cargo build --release -p arknova-py
mkdir -p py_ext && cp target/release/libarknova_rs.so py_ext/arknova_rs.so
cd ..

# 终端人机对战 Arkos 2.0 4.5B
python -m arkos_bot_api.cli_play --model 2.0 --preset high --maps map0,plana
```

### 3. 第三方引擎跨引擎对战（适配 `collinfeng/ark-nova-ai` 等外部 AI）
详见双语规范 **[`arkos_bot_api/PROTOCOL.md`](arkos_bot_api/PROTOCOL.md)**：
```bash
# 模式 1：外部 Bot 暴露 POST /choose_action 接入 Arkos 配对镜像裁判机
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset high \
  --external-http http://127.0.0.1:9000/choose_action \
  --external-name collinfeng-bot --deals 20 --maps map0,plana,plan13

# 模式 2：将 Arkos 2.0 作为 HTTP REST 或 --stdio (UCI/GTP) 引擎接入外部裁判机
python -m arkos_bot_api.server --model 2.0 --preset high --port 18800
python -m arkos_bot_api.server --stdio --model 2.0 --preset high
```

---

## 致谢与素材署名
- 静态网页版及本地 UI 的参考站卡面、游戏图标与组件素材源自 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN)（开源仓库 [Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)），完整清单与许可声明见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) 与 [third-party/](third-party/)。
