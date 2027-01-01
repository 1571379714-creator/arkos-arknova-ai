# Arkos External Bot API & Cross-Engine Match Protocol

**中文说明 + English Reference** — 专为本地运行 **`Arkos 2.2 (1.80B + MacroSearch v10)`** 与 **`Arkos 2.2 Universal (600M + MacroSearch v10 / v10-MP)`**（同时向后兼容 `Arkos 2.0 / 1.9`），以及第三方《方舟动物园》AI（如 [`collinfeng/ark-nova-ai`](https://github.com/collinfeng/ark-nova-ai) 或任何自研 Python/Rust/C++/Go 引擎）跨引擎实盘对战设计。

---

## 一、快速环境准备（编译 Rust PyO3 扩展）

1. **安装 Python 依赖**（PyTorch + NumPy；自动支持 NVIDIA CUDA / AMD ROCm / 纯 CPU）：
   ```bash
   pip install torch numpy
   ```
2. **编译 Rust 规则与搜索扩展**：
   - **`Arkos 2.2`（2P 海洋轮抽全 25 图旗舰 + `MacroSearch v10`）**：
     ```bash
     cd arknova-rs
     cargo build --release -p arknova-py
     mkdir -p py_ext
     # Linux / WSL / macOS:
     cp target/release/libarknova_rs.so py_ext/arknova_rs.so      # macOS 为 .dylib -> .so
     # Windows PowerShell:
     # Copy-Item target\release\arknova_rs.dll py_ext\arknova_rs.pyd
     ```
   - **`Arkos 2.2 Universal`（3P/4P 全规则 + 2P 基础/非轮抽/和平全 25 图 + `MacroSearch v10 / v10-MP`）**：
     ```bash
     cd arknova-rs-u22
     cargo build --release -p arknova-py
     mkdir -p py_ext
     cp target/release/libarknova_rs.so py_ext/arknova_rs.so      # Windows: arknova_rs.dll -> py_ext/arknova_rs.pyd
     ```
3. **自动下载并校验模型权重**（首次运行任意命令也会自动下载，或手动预下载）：
   ```bash
   python -m arkos_bot_api.models 2.2 2.2-universal
   ```

---

## 二、普通玩家：两种本地对战方式

### 方式 1：一键启动本地网页版（满血 `Arkos 2.2 1.80B` & `Arkos 2.2 Universal 600M`）
```bash
# 自动下载并校验 2.2 + 2.2-universal 权重 + 检测编译 + 启动仅监听 127.0.0.1 的去联机本地网页
python scripts/play_local.py --device auto --port 18793 --build
# 浏览器打开 http://127.0.0.1:18793/play
```

### 方式 2：零 Go / 零 Node 依赖，纯终端命令行对战
```bash
# 人机对战（Arkos 2.2 1.80B，2P 海洋轮抽全 25 图，随时输入 hint 查看建议）
python -m arkos_bot_api.cli_play --model 2.2 --preset high --maps map0,plana

# 3–4 人或基础版：切换至 Arkos 2.2 Universal 600M
python -m arkos_bot_api.cli_play --model 2.2-universal --preset high --players 3 --ruleset base --maps map0,plan1,plan2

# 观看 Arkos 2.2 1.80B vs Arkos 2.0 4.5B 配对换边对战（自动输出 WR / ΔVP / T / EF）
python -m arkos_bot_api.match_runner \
  --arkos-model 2.2 --arkos-preset medium \
  --opp-arkos-model 2.0 --opp-arkos-preset medium \
  --deals 10 --maps map0,plana,plan13
```

---

## 三、第三方引擎跨引擎对战指南（如 `collinfeng/ark-nova-ai`）

由于不同开源项目的内部状态张量（我们的 `enc_v21 / enc_v21u` 编码 vs 其他项目的特征）与微步动作索引互不兼容，**无法直接互换 `.pt` 权重文件**；请通过以下两种标准语义协议进行零泄漏、公平配对的跨引擎对战：

### 路径 A（最简单，推荐）：由 Arkos 做权威裁判，第三方 AI 暴露一个 HTTP 接口
第三方引擎（例如 `collinfeng/ark-nova-ai`）只需起一个极简 HTTP 服务（参考 [`examples/example_external_bot_server.py`](examples/example_external_bot_server.py)），实现 `POST /choose_action`：

- **请求 JSON**（严格零暗信息泄漏，已自动剥离牌库顺序与对手暗手牌/终局卡）：
  ```json
  {
    "game_id": "d0_ab:s1",
    "seat": 1,
    "config": {
      "seed": 20261300, "n_players": 2, "ruleset": "marine",
      "marine_draft": true, "peaceful": false, "seat_maps": ["map0", "map0"]
    },
    "observation": {
      "viewer_seat": 1,
      "deck_size": 198,
      "display": ["243", "207", "425", "235", "548", "525"],
      "base_projects": ["105", "102", "109"],
      "players": [
        {"idx": 0, "hand_size": 8, "final_cards_count": 2, "appeal": 0, "...": "..."},
        {"idx": 1, "hand": ["401", "..."], "final_cards": ["002", "014"], "appeal": 0, "...": "..."}
      ]
    },
    "legal_actions": ["[\"draft\",\"build_1\"]", "[\"draft\",\"cards_2\"]"],
    "history_keys": ["[\"draft\",\"animals_1\"]"]
  }
  ```
- **响应 JSON**：返回 `{"action_key": "..."}` 或 `{"action_idx": 0}`。
- **启动配对换边锦标赛**（每副牌双方互换先手，自动计算 `WR`、`ΔVP ± SE`、`T`、`EF = (VP + 114) / T`）：
  ```bash
  python -m arkos_bot_api.match_runner \
    --arkos-model 2.2 --arkos-preset high \
    --external-http http://127.0.0.1:9000/choose_action \
    --external-name collinfeng-bot --deals 50 --maps map0,plana,plan1a,plan2a
  ```

### 路径 B：由第三方引擎做裁判，调用 Arkos HTTP / Stdio UCI 服务器
启动独立 Arkos 引擎服务（默认 `Arkos 2.2 1.80B + MacroSearch v10`，或传 `--model 2.2-universal`）：
```bash
# HTTP 模式
python -m arkos_bot_api.server --model 2.2 --preset high --port 18800

# 或 UCI/GTP 风格 stdin/stdout JSON-Lines 进程模式（任意语言可拉起子进程）
python -m arkos_bot_api.server --stdio --model 2.2 --preset high
```

核心端点：
| 方法 & 路径 | 说明 |
| :--- | :--- |
| `GET /health` | 返回当前模型、`engine_family` (`v22`/`v22u`/`v20`/`v19`)、设备、支持座位数、预设清单 |
| `POST /sessions` | 创建托管对局，返回 `session_id`、零泄漏 `observation` 与 `legal_actions` |
| `GET /sessions/{id}?viewer_seat=0` | 查询指定视角的零泄漏公开局面与合法语义动作 |
| `POST /sessions/{id}/step` | 同步外部走法 `{"action_key": "..."}` |
| `POST /sessions/{id}/act` | 由 Arkos 决策 `{"preset": "high", "apply": true}`，返回 `chosen_key`、零泄漏 `val`、`top_candidates` |
| `POST /act_from_history` | 无状态增量缓存决策（传 `seed`、`seat_maps`、`history_keys` 直接返回最优动作） |

### 预设搜索档位对照（`preset`）
| 档位 | `Arkos 2.2 (1.80B)` 模式 | `Arkos 2.2 Universal (600M)` 模式 | 说明 |
| :--- | :--- | :--- | :--- |
| `low` / `fast` | 0-sim Greedy + 零泄漏 `V_obs v2` | 0-sim Greedy + 零泄漏 `V_obs v2` (`ECE=1.12%`) | 毫秒级（CPU 亦可瞬间响应） |
| `medium` | `v10-Light` (`SemanticSubStrat + C*_Uniform`) | `v10-Light` (2P) / `v10-Light-MP` (3P/4P 1-ply) | 轻量实时搜索（CPU 可用） |
| `high` | `v10-Fast` (`SemanticSubStrat + C*_Uniform`) | `v10-Fast` (2P) / `v10-Fast-MP` (3P/4P 1-ply) | 推荐实战档（GPU `<= 2.5s`） |
| `max` | `v10-Pro` (`bpb=3`, 3-ply) | `v10-Pro` (2P 3-ply) / `v10-Pro-MP` (3P/4P 1-ply) | 深度统计赛跑（推荐 GPU） |
| `ultra` | **`v10-Apex`**（2P 旗舰满血搜索） | `v10-Apex` (2P) / `v10-Apex-MP` (3P/4P 1-ply) | 旗舰高深搜索（推荐 GPU） |
