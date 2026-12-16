# Ark Nova AI 主训练线迁移交接文档（V4 · `Arkos 2.0` 阶段）

> **交接时间**：`2026-12-16 15:35 (UTC+8)`  
> **移交方**：原主训练对话 `62d009ae-a4dd-4df6-87b0-e70329d8518f`  
> **接管定位**：接管全部 **PPO 模型训练、权重评估归档、云端算力调度与 `Arkos 2.0` 研发主线**；两个现有协作对话保持完全不变。  
> **必读配套文档**：[ARKOS_2_0_DESIGN_IDEAS.md](file:///f:/ark%20nova%20ai/ARKOS_2_0_DESIGN_IDEAS.md)（架构总纲与避坑实证库）、[RESOURCE_COOP.md](file:///f:/ark%20nova%20ai/RESOURCE_COOP.md)（本机双对话锁与硬件配额协议）。

---

## 一、Day-0 首要必做事项（接管后立刻执行）

1. **向两个协作对话报备新 `conversationId`（均不变，保持 `send_message` 直连）**：
   - **搜索与前沿研究 / 红队审计对话**：`f8f1e94d-259b-4177-8140-d6e780ededb2`
     - **⚠️ 关键在途任务**：原训练对话已于 `2026-12-16 13:16` 向 `f8f1e94d` 发送了完整的 `Arkos 2.0 vs Arkos 1.8` 原始代码/配置/遥测材料，请其独立做**源码级红队跨对话审计**（排查 `2.0` 吃更多算力却在老 10 图明显落后 `1.8 Omni 3B` 的根因）。
     - **接管动作**：立刻用 `send_message` 通知 `f8f1e94d` 主训练线已迁至你的新 `conversationId`，请其将**红队审计结论直接发给你**（无需再发给旧对话 `62d009ae`）。
   - **线上服务与 `18793` 部署运维对话**：`3caf2703-4753-405e-b481-f8a5956f6caf`
     - **职责边界**：独占管理端口 `18793` / `8787` 线上推理服务（已完成 `Arkos 1.9 Universal 600M × MacroSearch v4.3 / v4.3-MP` 部署上线）。主训练线**绝不触碰 `18793 / 8787`**；通知其新 `conversationId` 备查即可。
2. **先等红队审计与用户拍板，勿擅自重启训练**：
   - 当前用户已指示暂停本地与云端全部训练并关闭 A100。在拿到 `f8f1e94d` 红队报告并向用户汇报方案前，**保持训练暂停、不新开云端计费实例**。
   - 如用户同意，可先用本地空闲 RX 9070（~2 分钟）对刚拉回的 `ema_2150M.pt` 补跑一次留出集 `20261209` 0-sim 评测（`2.15B` 尚未评测）。

---

## 二、当前环境、算力与磁盘状态快照

| 资源维度 | 当前状态（`2026-12-16 15:35` 实测） | 关键说明 |
| :--- | :--- | :--- |
| **本地 GPU（RX 9070, 15.8 GB VRAM, ROCm 7.2.1）** | **100% 空闲**（无训练进程，`gpu_heavy.lock` 空闲） | `M5-Large v2 (44M)` 实测速度 `12.0–14.2k dec/s`（`mb=2048, envs=2×1024×32`） |
| **Colab 云端实例** | **`0` 台运行**（原 A100 `runtimes/r-52e4f415...` 已验证备份后彻底删除） | 注意账号开 H100/A100 存在冷却期；L4 仅支持 `SHAPE_STANDARD` |
| **本地磁盘余量** | **WSL `/`：`879 GB`** · **`F:`：`186.72 GB`** · **`C:`：`18.7 GB`** | `F:` 刚完成 Tier 1+2+3 清理（释放 `+182.2 GB`，每周保留 1 个历史检查点） |
| **后台任务 / 定时器** | **全部清空（0 运行）** | 无任何遗留进程或定时轮询 |

---

## 三、代码仓库与模型资产地图（严格隔离红线）

### 3.1 代码仓库（严禁跨分支混用）

| 路径 | 分支 & 最新 Commit | 归属与权限 | 说明 |
| :--- | :--- | :--- | :--- |
| WSL `/root/arknova-rs` | `arkos20-25map` @ **`a7c456e`**（工作区干净） | **主训练线独占可写** | `Arkos 2.0` 25 图 Rust 引擎 + `M5-Large v2` 训练主仓（含 `e93867f` 跨架构外部对手、`a7c456e` `--build2-force-prob` 注入、`071ddb6` `--upg-explore-prob`、`c6d1b91` 50/50 MoE） |
| WSL `/root/arknova-rs-u19` | `arkos19-universal` @ **`dd34911`** | 结项冻结（勿混入 2.0） | `Arkos 1.9 Universal`（2P/3P/4P × Base/Marine × 25 图全兼容） |
| WSL `/root/arknova-rs-v41`, `-v43`, `-u19-v43` | 搜索线独立副本 | **仅 `f8f1e94d` 可写** | `MacroSearch v4.1 / v4.3 / v4.3-MP` 源码与运行副本，训练线只读勿改 |
| `F:\OpenAI\...\research\python-marine-draft-20261114\{arknova, data}` | 冻结 Python 规则真值 | **全局只读冻结** | Rust 引擎 0-diff Parity 权威真值源，严禁修改 |
| `F:\OpenAI\...\research\ppo-v1\rocm-env.sh` | ROCm 激活脚本 | **只读保护** | 本地 WSL ROCm 训练必 `source` |

> **关键路径基准**：
> - NTFS 训练输出根：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\`（WSL 挂载 `/mnt/f/OpenAI/.../arknova-training/`）
> - 正式发布模型库：`f:\ark nova ai\models\`
> - 历史每周归档（8 周，共 `0.17 GB`）：`F:\OpenAI\...\arknova-training\legacy_weekly_archive\YYYY-Www\`（索引见 `MANIFEST.json`；注：原 `research\arknova-search-exp\` 已随 Tier 1 清理，其中 `ema_1650M_vobs.pt` 归档于 `2026-W50`，活跃搜索代码完整保留在 WSL `/root/arknova-rs-v4*`）。

### 3.2 已交付冻结模型资产

| 系列 | 状态 | 权威路径 | 核心战力摘要 |
| :--- | :---: | :--- | :--- |
| **`Arkos 1.8`**（17/17 完整） | **已结项冻结** | `f:\ark nova ai\models\arkos-1.8\`（含 `MODEL_CARD.md` / `MANIFEST.json`） | `arkos_1.8_omni_3b.pt`（`M4 10.9M`, 10 图通用标杆，**当前 `2.0` 陪练对手**）；`arkos_1.8_map0_3b.pt`；10 张单图 `map{0,a,1a..8a}_pro_1b.pt`；`map0_sp2_300m.pt` |
| **`Arkos 1.9 Universal 600M`** | **已完结并上线 `18793`** | `f:\ark nova ai\models\arkos-1.9\arkos_1.9_universal_600m.pt`（71.5 MB, SHA256 `a3c7a73d...e39baa`） | `18.73M` (`v18 max_seats=4`, `V_obs` 零泄漏)；留出集胜 `1.6 Universal (ema_289M.pt)` **`86.5%–100.0%`**（`+35.1~+66.3 VP`, `EF 3.82–4.24`）；2P 胜 `1.8 Omni 3B`：`exp7 67% (+8.3 VP)`, `Base 25m 63% (+11.6 VP)`, `10m 48% (-1.6 VP)` |
| **`1.6 Universal` 基线** | **只读参照** | `F:\OpenAI\...\python-marine-draft-20261114\experiments\py-20m-mix25-u24k-cont-fp32-20261125\ema_289M.pt` | 历史多人数对照基准，严禁删除 |

---

## 四、`Arkos 2.0 (M5-Large v2)` 训练现状、精确数据与断点清册

### 4.1 架构配置（`43,963,771` 参数）
完整初始配置见 [config.json](file:///F:/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/arknova-rs/runs/arkos20_m5l_v2_25map/config.json)：
- `m5_large=True` (`state_dim=448`, `trunk_hidden=1280`, `trunk_blocks=4`, `card_dim=128`, `option_dim=192`, `pol_hidden=256`, `map_cell_dim=64`, `hex_gnn_layers=3`, `hex_use_3hop=True`)
- `set_encoder="count_set"`, `set_attention=1`, `set_queries=16`, `attention_heads=4`
- `use_cross_entity=True` (`dim=192, layers=2`), `use_policy_moe=True` (`4` experts, `rank=256`, `moe_split_ffn=True`, `moe_balance_coef=0.02`)
- `use_v19_map_features=True`, `map_pool="25maps"`, `map_weights="family_balanced"`
- `use_inc_aux=True` (`world=0.25, obs=0.25, pol=0.0`), `use_aux_heads=True`, `value_head="mse"`, `obs_val_coef=0.0`（训后统一 `fit_vobs`）
- **⚠️ 注意与 `1.8` 的配置差异**：`no_map_layer_scale=False`（`1.8` 为 `True`）、`set_encoder="count_set"`（`1.8` 为 `"set_film"`）。

### 4.2 训练演进轨迹与留出集定量战绩（`seed=20261209`, 0-sim Greedy, `trunc=0`）

1. **Stage 1–2（`0 → 1.65B`，纯自博弈，A100 `~20k dec/s`）**：
   - `1.0B` 曾出现 3 升级局部盆地（2 盾 `100%` 开人、`SponII=0%`、`BuildII=0%`）；`1.0B → 1.5B` 自发解锁 `Sponsors II (79%–90%)` 并以 `70% / +10.7 VP` 击败 `1.0B`（详报 [eval_3way_20_15b_1b_vs_18_1b.json](file:///F:/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/arknova-rs/runs/arkos20_m5l_v2_25map/eval_3way_20_15b_1b_vs_18_1b.json)）。
   - 但 `1.5B` 在老 10 图对 `1.8 Omni 3B` 仅 `17.0% / -24.94 VP`（`EF 3.254 vs 4.008`），`exp7` 仅 `28.6% / -13.13 VP`；且 **`Build II` 跌为 `0%`**。
2. **Stage 3A（`1.65B → 1.70B`，已丢弃回滚）**：改 `schedule_decisions 3B→10B` 时触发 `ent_coef` 意外阶跃跳涨（`0.0114→0.0160`）导致棋力回退，已彻底回滚至纯净 `1.65B`。
3. **Stage 3B 救援（`1.65B → 2.00B`，A100 `27.8k dec/s` [+38%]）**：
   - 改为 `mb=4096`, `lr=2.0e-4`, `ent 0.010→0.0055 @ 5B`, 接入 `20%` 冻结 `1.8 Omni 3B` 跨架构陪练（commit `e93867f`）。
   - **600 局验证留出集战果**（[eval_2000M_verified.json](file:///F:/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/arknova-rs/runs/arkos20_m5l_v2_25map/eval_2000M_verified.json)）：

| 对阵（`seed=20261209`, 0-sim Greedy, `trunc=0`） | 局数 | 胜率 WR | 配对 `ΔVP ± SE` (`p`) | `EF` (A vs B) | `T` | A 方 `Build II` (非11) / `Spon II` |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: |
| `2.0-2B` vs `2.0-1.5B`（老 10 图） | 100 | **`61.5%`** | **`+13.42 ± 3.03`** (`9e-6`) | `3.634` vs `3.256` | `35.55` | `1.0%` / `97.0%` |
| `2.0-2B` vs `2.0-1.5B`（新扩 7 图） | 70 | **`68.6%`** | **`+11.37 ± 2.75`** (`3.7e-5`) | `3.490` vs `3.177` | `36.34` | `0.0%` (`plan11: 10%`) / `91.4%` |
| `2.0-2B` vs `2.0-1.5B`（原版 8 图） | 80 | **`63.1%`** | **`+8.71 ± 2.95`** (`0.003`) | `3.669` vs `3.419` | `34.88` | `0.0%` / `98.8%` |
| `2.0-2B` 镜像自战（全 25 图） | 100 | `50.0%` | `0.00` | **`3.573`** (1.5B 为 `3.377`) | `34.00` | `0.0%` / `92.0%` |
| `2.0-2B` vs `1.8 Omni 3B`（老 10 图） | 100 | `29.5%` | `-14.21 ± 2.36` (`0.0`) *(较 1.5B +10.73)* | `3.586` vs `4.020` | `32.75` | `0.0%` vs `100%` / `93.0%` |
| `2.0-2B` vs `1.8 Omni 3B`（新扩 7 图） | 70 | **`44.3%`** | **`-0.63 ± 3.01`** (`0.83`) *(较 1.5B +12.50)* | **`3.610` vs `3.628`** | `35.09` | `0.0%` vs `100%` / `94.3%` |
| `2.0-2B` vs `1.8 Omni 3B`（原版 8 图） | 80 | `33.8%` | `-11.88 ± 2.48` (`2e-6`) | `3.523` vs `3.872` | `33.95` | `0.0%` vs `100%` / `96.2%` |

4. **Stage 3C（`2.00B → 2.14B`，已丢弃回滚）**：沿用 `lr=2.0e-4 + logit_z=0.0015` 在 `2.09B–2.14B` 发生严重 `logit_z=60.0 / kl=0.47` 数值爆炸，已回滚至纯净 `2.00B`。
5. **Stage 3D 稳态化（`2.00B → 2.15B`，A100 `27.8k dec/s`，干净落盘）**：
   - 收紧为 `lr=1.0e-4`, `logit_z_coef=0.0040`, `max_grad_norm=0.5`, 20% `1.8 Omni 3B` 陪练；全程 `logit_z` 稳定在 `1.87–2.25`、`kl=0.010–0.025`、`ev_win=0.90–0.91`、`ev_mgn=0.94–0.95`，实训至 `2.186B` 后按指令停机，**`2.15B`（`u=17987 / 2,150,091,932`）已完整拉回并双重校验**（尚未跑 `20261209` 留出评测）。
6. **并行探索支线（方案 1 · 本地 RX 9070，已安全暂停于 `25M`）**：
   - 目录：WSL `/root/arknova-rs/runs/arkos20_m5l_v2_25map_b2inject/`（暂仅在 WSL，未镜像 NTFS）。
   - 做法：基于 `ema_2000M.pt` 热启，`--build2-force-prob 0.40`（`120M→180M` 线性退火至 `0`，commit `a7c456e`：按 `(episode_id, seat)` 确定性触发、且在 `UpgradeOrWorker` 2 盾节点严格保留 `Worker` 选项不污染开人决策），搭配 `20%` `1.8 Omni 3B` 陪练 + `asym_selfplay_prob=0.25` + `lr=1e-4, logit_z=0.004, max_grad_norm=0.5`。
   - 暂停快照：`u=425 / 24.95M`（`ema_25M.pt` + `latest.pt` 已保存），`12.0–14.2k dec/s`，`z=1.82, kl=0.0128`，非强制局自由选 `Build II` 率由 `0%` 升至 `1.01%`（刚起步，远未到判断拐点）。

### 4.3 `Arkos 2.0` 已校验断点清单（WSL & NTFS 双备份）

| 文件 | 大小 | 存放位置 | `SHA256`（已验证一致） |
| :--- | ---: | :--- | :--- |
| `ema_2000M.pt` | `337.3 MB` | NTFS `.../runs/arkos20_m5l_v2_25map/` | `2c32271de24b96d9615d4040ebd4a84bf7b522f61ed59f1acf1decfaa7fb58a6` |
| `ema_2150M.pt` | `337.3 MB` | WSL `/root/arknova-rs/runs/arkos20_m5l_v2_25map/` + NTFS 同路径 | `dd3ad127f65aa1d72d0295f368b3706d946dfe165d3a61dd04b46a8deaebf3e6` |
| `ema_2150M_bf16.pt` | `84.4 MB` | WSL + NTFS 同路径 | `532c8695c9498046ca954c826a447692a8d7eadf85ff072ec80c937ec539c8d0` |
| `latest_2150M_stage3d_final.pt` | `672.5 MB` | WSL（兼作 `latest.pt`）+ NTFS 同路径 | `f3d0aed610acfe41f30d6def9028fe1001fa0aec05c4dca966b1927c03f8e195` |
| `b2inject` (`ema_25M.pt` / `latest.pt`) | `338M / 673M` | WSL `/root/arknova-rs/runs/arkos20_m5l_v2_25map_b2inject/` | 本地运行生成，安全停机落盘 |

---

## 五、已上报 `f8f1e94d` 红队审计的核心疑点清单

为什么 `Arkos 2.0 (44M, 2B)` 消耗了更多算力，在老 10 图上仍落后于 `Arkos 1.8 Omni (10.9M, 3B)` `-14.2 VP`？除 `25` 图摊薄单图样本与 `Build II = 0%` 单极锁死外，已向 `f8f1e94d` 重点标出以下可疑代码/超参差异（接管后与红队报告逐条核对）：

1. **`no_map_layer_scale` 反转**：`1.8` 显式关闭（`--no-map-layer-scale`），`2.0` 默认开启（`no_map_layer_scale=False`）——是否导致 HexGNN 地图空间残差被长期压扁？这与老 10 图（`map0 -26.5 VP, plana -20.0 VP, plan1 -29.2 VP`）重度掉分高度可疑。
2. **`set_encoder` 改动**：`1.8` 用 `set_film`，`2.0` 改 `count_set` + `CrossEntityBridge`——是否存在手牌/展示区-状态交互退化？
3. **`target_kl` 在 `epochs=1` 下失效**：`train_ppo.py` 内早停条件写了 `if target_kl > 0.0 and ep > 0`，导致 `epochs=1` 时 KL 早停永不生效，也是 Stage 3C `z=60 / kl=0.47` 爆炸未能刹停的帮凶。
4. **MoE Router 与 `inc_aux` 交互**：需核查 4 专家是否真正在按局势/流派特化（`moe_row_ent ≈ 0.33`）还是流于均值分流。
5. **早期 `upg_rkl` + `W2@1w` 课程的副作用**：`0→1B` 期间 `2.0` 从“全 3 升级”直接滑入“95% Sponsors II / 0% Build II”单极盆地，是否与早期 `upg_rkl` 偏置或 `Build II` 后期复杂布局在早期难以正反馈有关。

---

## 六、工程硬红线与高频踩坑清单（必读！）

### 6.1 绝对红线
- **严禁触碰端口 `18793` / `8787`**（归 `3caf2703` 管理）。
- **严禁修改或删除**：冻结 Python Oracle（`python-marine-draft-20261114/{arknova,data}`）、`ema_289M.pt`、`ppo-v1/rocm-env.sh`、`.coop_locks/`、`f:\ark nova ai\models\`。
- **严禁在留出种子 `20261209 / 20261219 / 20262000` 上训练或调参**（调参开发用 `20261300`）。
- **严禁 `git push` 或写 Google Drive**。
- **任何 Colab 实例销毁前**：必须先将权重拉回本地并完成 **`SHA256` + `torch.load` 校验**；单实例接近 24h 限制前务必提前备份。
- **所有评测必报指标**：胜率 `WR`、配对 `ΔVP ± SE (p)`、单人回合 `T`、得分效率 **`EF = (VP + 114) / T`**、`Build II / Sponsors II` 升级率、`fail=0, trunc=0`。

### 6.2 血泪工程技巧（直接省下数小时踩坑）
1. **`.gemini` 目录实际在 `F:` 盘**：`C:\Users\Administrator\.gemini` 是指向 `F:\Antigravity\.gemini` 的软链！大文件下载暂存请放 `C:\Temp\` 或 WSL `/tmp`（`879 GB` 空闲），不要写进 `scratch/` 撑爆 `F:`。
2. **Colab 下载提速 50×**：WSL2 NAT 走不到 Windows 本地代理（白天直连仅 `0.04 MB/s`），大权重请用 **Windows 原生 `curl.exe`**（走系统代理实测 `2.0–3.7 MB/s`）。
3. **`CARGO_TARGET_DIR` 拷贝陷阱**：`/root/arknova-rs/scripts/env.sh` 设置了 `CARGO_TARGET_DIR=/root/cargo-target/arknova-rs`。重编 Rust 后，新 `libarknova_rs.so` 在 **`/root/cargo-target/arknova-rs/release/libarknova_rs.so`**，绝不要从旧 `/root/arknova-rs/target/release/` 拷贝！
4. **自定义评测脚本 `owner` 字段 Bug**：手工拼 batch 调 `e.encode_v17(..., v18_housing=True)` 时，**必须重算 `batch["owner"] = np.repeat(np.arange(len(counts)), counts)`**（切勿直接拼接单环境全 0 的 `owner` 数组！）。此外 `ParityEnv(seed, map_name)` 默认即为 Marine Draft，无 `marine_draft` 入参。
5. **CUDA ↔ ROCm 跨后端续训**：ROCm（本地 RX 9070）下需设 `--no-fused-adam`（或不传 `--fused-adam`）及 `--rollout-cuda-graph off`；`train_ppo.py` 已内置加载 `optimizer` 后重置 `pg["fused"]` 补丁。
6. **本机资源协作**：跑重型 GPU/编译任务前遵守 [RESOURCE_COOP.md](file:///f:/ark%20nova%20ai/RESOURCE_COOP.md)（`.coop_locks/gpu_heavy.lock`、`CARGO_BUILD_JOBS=12`、`nice -n 10`、`MemAvailable >= 4.0 GiB`、`TORCHINDUCTOR_COMPILE_THREADS=4`、`MALLOC_ARENA_MAX=2`）。

---

## 七、接管后的推荐推进路线（待红队结论后与用户拍板）

1. **先收齐两份客观依据**：
   - 获取 `f8f1e94d` 的 `Arkos 2.0 vs 1.8` 红队源码审计结论；
   - 在本地 RX 9070 上用 `eval_2000M_verified.json` 同口径跑一次 `ema_2150M.pt` vs `ema_2000M.pt` & `1.8 Omni 3B` 的 0-sim 留出评测（~2 分钟），量化 Stage 3D (`2.00B→2.15B`) 的净增量。
2. **根据红队结论二选一推进**：
   - **若红队定位到明确架构/代码硬伤**（如 `map_layer_scale` / `count_set` / `v19` 编码 / `target_kl` 问题）：优先做受控小步消融验证修复，再决定热修续训还是开干净 `Arkos 2.0 v3`。
   - **若红队确认无致命架构 Bug、核心瓶颈是单极盆地与算力稀释**：继续用本地空闲 RX 9070 推进 `b2inject`（`25M → 100M–150M`）验证方案 1 能否真正解锁双流派 `Build II + Sponsors II`，验证通过后再结合 H100/A100 放量续跑。
