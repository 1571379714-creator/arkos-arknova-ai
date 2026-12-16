# Arkos External Bot API & Cross-Engine Match Protocol

**中文说明 + English Reference** — 专为本地运行 `Arkos 1.8 / 1.9 Universal` 以及第三方《方舟动物园》AI（如 [`collinfeng/ark-nova-ai`](https://github.com/collinfeng/ark-nova-ai) 或任何自研 Python/Rust/C++/Go 引擎）跨引擎实盘对战设计。

---

## 一、快速环境准备（仅需一次编译 Rust 引擎）

1. **安装 Python 依赖**（PyTorch + NumPy；自动支持 NVIDIA CUDA / AMD ROCm / CPU）：
   ```bash
   pip install torch numpy
   ```
2. **编译一次统一 Rust 规则与搜索扩展**（单个 `arknova_rs` 同时支持 **`Arkos 1.9 Universal`** [2P–4P × 全 25 图] 与 **`Arkos 1.8`** [2P 10 图]，以及 `MacroSearch v4.3 / v4.3-MP`）：
   ```bash
   cd macro-search/v43-mp
   cargo build --release -p arknova-py
   mkdir -p pylibs
   # Linux / WSL / macOS:
   cp target/release/libarknova_rs.so pylibs/arknova_rs.so      # macOS 为 .dylib -> .so
   # Windows PowerShell:
   # Copy-Item target\release\arknova_rs.dll pylibs\arknova_rs.pyd
   ```
3. **自动下载并校验模型权重**（首次运行任意命令也会自动下载，或手动预下载）：
   ```bash
   python -m arkos_bot_api.models 1.9-universal 1.8-omni-3b 1.8-map0-3b
   ```

---

## 二、普通玩家：两种本地对战方式

### 方式 1：一键启动本地网页版（满血 `Arkos 1.8 / 1.9 Universal × MacroSearch v4.3-MP`）
```bash
# 自动下载权重 + 检测编译 + 启动仅监听 127.0.0.1 的去联机本地网页
python scripts/play_local.py --model 1.9-universal --device auto --port 18793 --build
# 浏览器打开 http://127.0.0.1:18793/play
```

### 方式 2：零 Go / 零 Node 依赖，纯终端命令行对战
```bash
# 人机对战（支持 2-4 人、基础/海洋、全 25 图、随时输入 hint 查看 Arkos 建议）
python -m arkos_bot_api.cli_play --model 1.9-universal --preset high --players 2 --maps map0,plana

# 观看 1.9 Universal vs 1.8 Omni 3B 配对换边对战（自动输出 WR / ΔVP / T / EF）
python -m arkos_bot_api.match_runner \
  --arkos-model 1.9-universal --arkos-preset medium \
  --opp-arkos-model 1.8-omni-3b --opp-arkos-preset medium \
  --deals 10 --maps map0,plana
```

---

## 三、第三方引擎跨引擎对战指南（如 `collinfeng/ark-nova-ai`）

由于不同开源项目的内部状态张量（我们的 `v18` 图特征 vs 其他项目的特征）与微步动作索引互不兼容，**无法直接互换 `.pt` 权重文件**；请通过以下两种标准语义协议进行零泄漏、公平配对的跨引擎对战：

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
    --arkos-model 1.9-universal --arkos-preset high \
    --external-http http://127.0.0.1:9000/choose_action \
    --external-name collinfeng-bot --deals 50 --maps map0,plana,plan1a,plan2a
  ```

### 路径 B：由第三方引擎做裁判，调用 Arkos HTTP / Stdio UCI 服务器
启动独立 Arkos 引擎服务（自动加载 `1.8` 或 `1.9 Universal` + `MacroSearch v4.3 / v4.3-MP`）：
```bash
# HTTP 模式
python -m arkos_bot_api.server --model 1.9-universal --preset high --port 18800

# 或 UCI/GTP 风格 stdin/stdout JSON-Lines 进程模式（任意语言可拉起子进程）
python -m arkos_bot_api.server --stdio --model 1.9-universal --preset high
```

核心端点：
| 方法 & 路径 | 说明 |
| :--- | :--- |
| `GET /health` | 返回当前模型、设备、支持座位数、搜索预设清单 |
| `POST /sessions` | 创建托管对局，返回 `session_id`、零泄漏 `observation` 与 `legal_actions` |
| `GET /sessions/{id}?viewer_seat=0` | 查询指定视角的零泄漏公开局面与合法语义动作 |
| `POST /sessions/{id}/step` | 同步外部走法 `{"action_key": "..."}` |
| `POST /sessions/{id}/act` | 由 Arkos 决策 `{"preset": "high", "apply": true}`，返回 `chosen_key`、零泄漏 `val`、`top_candidates` |
| `POST /act_from_history` | 无状态增量缓存决策（传 `seed`、`seat_maps`、`history_keys` 直接返回最优动作） |

### 预设搜索档位对照（`preset`）
| 档位 | 引擎模式 | 说明 |
| :--- | :--- | :--- |
| `low` / `fast` | 0-sim Greedy + 零泄漏 `V_obs` | 毫秒级（CPU 亦可瞬间响应） |
| `medium` | `MacroSearch v4.3 / v4.3-MP` 轻量档 | 8–12 世界前瞻 |
| `high` | `MacroSearch v4.3 / v4.3-MP` 标准档 | 12–16 世界 + 统计赛跑验证 |
| `max` | `StudentT_V64 v4.3` | 24–48 世界深搜（推荐 GPU） |
| `ultra` | `Gen4_Titan v4.3` | 满血 3 阶段 128 世界统计赛跑（推荐 GPU） |
