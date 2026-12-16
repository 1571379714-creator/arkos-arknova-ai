# Ark Nova PPO 训练交接文档

> 生成时间：2026-12-03
> 当前状态：所有训练与本地看板守护进程均已停止（`8799`、`8788`、`8787` 为 DOWN；线上服务端口 `18793` 为 UP，请勿干扰）。

---

## 1. 项目目录位置（重要：勿与当前 IDE 工作区混淆）

- **当前打开工作区 `f:\ark nova ai`**：仅包含前端 3D 项目（`index.html`、`启动游戏.bat`），**不是训练代码库**。
- **训练工作根目录**：
  - Windows：`F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training`
  - WSL2：`/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training`
- **Python RL 主代码仓库**：
  - `<训练根目录>\research\python-marine-draft-20261114`

---

## 2. 运行环境与 Python 解释器

| 用途 | 路径 | 说明 |
| :--- | :--- | :--- |
| **WSL2 GPU 训练/测试主环境** | `/root/arknova-ppo/venv/bin/python` | 运行前必须先执行 `source <训练根目录>/research/ppo-v1/rocm-env.sh`（否则缺少 `libroctx64.so.4`） |
| **Windows PyTorch 环境** | `F:\OpenAI\Documents\Codex\.venvs\arkppo\Scripts\python.exe` | 用于 `8788` 观战对局录制与本地权重校验（不含 `pytest`，跑单测用 `unittest`） |
| **Windows 轻量 Python** | `C:\Users\Administrator\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe` | 用于运行 `8799` 监控看板与轻量 JSON/HTTP 检查 |

**WSL2 GPU 训练必备环境变量**（详见现成 `launch.sh`）：
```bash
export ARKNOVA_FASTFORWARD=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```
> 注意：若在 Windows 下编辑 `.sh` 启动脚本，运行前务必去除 `\r\n` 换行符（转为 LF）。

---

## 3. 核心源码与可用工具清单

### 3.1 `arknova/rl/` 核心模块（位于主代码仓库下）
- `arknova/rl/env.py`：自博弈环境 `SelfPlayEnv`、多进程采样 `VecEnv` / `_worker`、终局结算 `seat_outcomes`。已扩展支持：
  - `--speed-bonus`：冲线速度奖励幅度
  - `--speed-target-turns`：基准每方回合数
  - `--speed-one-sided`：仅奖快胜、败方固定 `-1`（防劣势方拖局止损）
- `arknova/rl/train` 入口在 `tools/train_ppo.py`（见下）
- `arknova/rl/encode.py` / `arknova/rl/model.py`：状态编码与网络结构（支持 Plan A `4.75M` 参数：`--map-encoder --map-cell-dim 48 --hierarchical-actions`）
- `arknova/rl/match.py`：多局镜像批量对抗引擎与统计汇总（`match` / `summary`）
- `arknova/rl/play.py`：推理 Bot 与前瞻搜索（含 `PolicyBot`、`SearchPolicyBot`）
- `arknova/rl/elo.py` / `arknova/rl/league.py`：多人 Elo 与联盟训练逻辑

### 3.2 `tools/` 常用训练与评测工具
- `tools/train_ppo.py`：主 PPO 训练脚本（支持 `--learner async`、`--bf16`、`--turn-gae`、`--adaptive-lr`、`--bench`、`--resume` 等）。
- `tools/rl_eval.py`：标准评测工具（无需改动训练进程即可跑）：
  - `match` 模式：模型对模型批量对抗（`--against OTHER.pt --games 200 --maps map0 --marine-preview --marine-draft --promo-packs all`）
  - `versus` 模式：模型对战规则 `greedy` 或 `lookahead` Bot
  - `log` 模式：逐回合打印单局自战日志
- `tools/bench_rl.py`：`profile`（单进程耗时分析）与 `vec`（多进程采样吞吐压测）
- `tools/compare_bots.py`：启发式权重之间头对头评测
- 其他辅助脚本：`tools/train_exit.py`、`tools/train_league.py`、`tools/ckpt_sweep.py`、`tools/plot_runs.py`、`tools/rl_panel.py`

### 3.3 单元测试（位于 `tests/` 与看板目录）
- `tests/test_rl_speed.py`（4 项：`unittest` 格式，验证零和/单边 `speed_bonus`、`SelfPlayEnv` 与 `VecEnv`）
- `tests/test_rl_plan_a.py`（4 项）
- `tests/test_rl_search.py`（5 项）
- `work/ppo-dashboard-20261105/test_monitor.py`（4 项：`python -m unittest -v test_monitor`）
  > 注：WSL 与 Windows 环境下均未安装 `pytest`，运行 `test_rl_plan_a.py` / `test_rl_search.py` 时若报错缺 `pytest`，可用极简 `pytest.importorskip` stub 或安装 `pytest` 后运行。

---

## 4. 看板与观战工具（含端口红线）

> **🚫 红线**：**严禁触碰端口 `8787` 与 `18793`**（`18793` 当前在线，用于外部推理对接）。

### 4.1 `8799` 训练监控面板
- 目录：`<训练根目录>\work\ppo-dashboard-20261105`
- 主程序：`monitor.py`
- 配置文件：`active-run.json`（旧 25 图专精矩阵与记录模块已移除，`index.html` 在无 `map_queue` 时会自动隐藏专精矩阵）
- 启动命令（PowerShell）：
  ```powershell
  $dash = "F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\work\ppo-dashboard-20261105"
  $py = "C:\Users\Administrator\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
  & $py -u "$dash\monitor.py" --port 8799 --manifest "$dash\active-run.json"
  ```
- 接口：`http://127.0.0.1:8799/`、`http://127.0.0.1:8799/api/status`

### 4.2 `8788` 观战与录播入口
- 目录：`<训练根目录>\work\ppo-watch-20261105`
- 主程序：`serve.py`（依赖 `training_link.py` 读取 `active-run.json` 指向的 `run_dir` 与 **`config_path`**；新增实验务必在实验目录写好 `config.json`，否则 `8788` 会报 `FileNotFoundError`）
- 启动命令（PowerShell）：
  ```powershell
  $watch = "F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an\outputs\arknova-training\work\ppo-watch-20261105"
  $py = "F:\OpenAI\Documents\Codex\.venvs\arkppo\Scripts\python.exe"
  & $py -X utf8 -u "$watch\serve.py" --port 8788
  ```
- 接口：`http://127.0.0.1:8788/`、`http://127.0.0.1:8788/api/watch/status`

---

## 5. 现有实验进度与重要模型检查点（均已核实存在）

路径均相对于 `<训练根目录>\research\python-marine-draft-20261114\`：

### 5.1 最新停止实验：`experiments/py-5m-map0-rush-async-16x32x32-20261128/`
- **目标**：`map0` 双人海洋预览 + 轮抽 + 全 Promo 包（`--maps map0 --seats 2 --marine-preview --marine-draft --promo-packs all`）冲线专精，Plan A `4,752,978` 参数，从头冷启动。
- **断点位置**：
  - 日志最新记录（`history.jsonl`）：`u=7641`（`125,190,144` decisions，`game_turns=39.5`，`score=11.1`，`entropy=0.245`，`lr=4.91e-5`）
  - 可续训检查点（`model.pt`）：`u=7625`（`124,928,000` decisions），含 `ema_8M.pt` ~ `ema_122M.pt`、一阶段备份 `snapshots/phase1_backup_model.pt`（`u=6900`）
  - 启动脚本与配置：`launch.sh`、`config.json`（二阶段配置已就绪：`--gamma 0.998 --lam 0.965 --speed-bonus 0.12 --speed-target-turns 43.0 --speed-one-sided --lr 8e-5 --kl-target 0.004 --entropy 0.010 --entropy-final 0.002 --max-decisions 300000000`，三基准同时测 `154.8M`、`289M`、`spec/map0`）
- **停止前关键战绩（100 局 `--bench`）**：
  - `u=7500 (122.88M)`：vs `154.8M EMA` `68.0% (+9.08)`；vs `289M EMA` `61.0% (+5.36)`；vs `spec/map0 EMA` `29.0% (-10.37)`（对比一阶段 `ema_98M.pt` 200 局实测 vs `spec/map0` 的 `24.5% / -14.26`，切二阶段长视野后分差已明显收窄）。

### 5.2 另一暂停实验与常用基准权重
| 名称 | 路径 | 说明 |
| :--- | :--- | :--- |
| **Plan A 全图暂停实验** | `experiments/py-5m-plana-x6-async-16x32x32-20261127/model.pt` | `maps=all` 2 人海洋轮抽，快照至 `ema_196M.pt` / `model_196M.pt`（`launch.sh`、`config.json` 完整） |
| **154.8M 通用基线** | `experiments/py-5m-mix25-promo-2p-draft-16x16x32-20261118/snapshots/final_ema_u18900_154828800.pt` | 25 图 2 人轮抽经典基线 |
| **289M 强基线** | `experiments/py-20m-mix25-u24k-cont-fp32-20261125/ema_289M.pt` | 20M 参数 25 图强基线 |
| **314M 精修模型** | `experiments/py-20m-mix25-u31k-refine-fp32-20261125/model_314M.pt` | 20M 参数 25 图后续精修版 |
| **旧 `map0` 单图专精强基线** | `experiments/spec_2p_marine_draft_20261119/map0/snapshots/final_ema_u1184_10002432.pt` | 原 25 图专精队列 `#25`（基于 `r1` `final_ema_u16646_136364032.pt` 再专精 `10M`，用 `gamma=0.999` 训成，36.7 回合均分 ~15） |

---

## 6. 新对话快速上手指令模板

若新开对话从中断点继续训练 `py-5m-map0-rush-async-16x32x32-20261128`：
1. 先把 `work/ppo-dashboard-20261105/active-run.json` 里的两个 `"stage": "stopped"` 改回 `"running"`；
2. 按上文第 4 节命令在后台拉起 `8799` 看板与 `8788` 观战服务；
3. 在 WSL2 中检查无残留 `train_ppo.py` 后，直接执行 `launch.sh`（脚本会自动检测 `model.pt` 存在并追加 `--resume`）：
   ```bash
   wsl -- bash -lc 'pgrep -af train_ppo.py || exec "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114/experiments/py-5m-map0-rush-async-16x32x32-20261128/launch.sh"'
   ```
4. 若想改用 `tools/rl_eval.py` 单独评测（例如对比 `ema_122M.pt` 与 `spec/map0` 200 局）：
   ```bash
   wsl -- bash -lc 'cd "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114" && source ../ppo-v1/rocm-env.sh && /root/arknova-ppo/venv/bin/python tools/rl_eval.py experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_122M.pt match --against experiments/spec_2p_marine_draft_20261119/map0/snapshots/final_ema_u1184_10002432.pt --games 200 --maps map0 --marine-preview --marine-draft --promo-packs all'
   ```
