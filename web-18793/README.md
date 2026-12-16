# Ark Nova Web UI（原 `18793` 本地单机去联机版）& GitHub Pages 静态 WASM 版

> **在线即玩（纯静态 GitHub Pages · WASM 离线版）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(零后端、免下载权重、秒开全 25 图基础版/海洋世界与内置纯 Go `legacy-full` 启发式 AI；已彻底移除远程联机与隧道功能。)*

## 本目录说明（`web-18793/`）

本目录收录了原本地 `18793` 完整前端与 Go/Python 神经推理桥接源码，并按公开仓库要求做了以下清理：
1. **彻底移除远程联机功能**：删除了 `remote_tunnel.py`、`start-remote.cmd`、`stop-remote.cmd`、Cloudflare 隧道脚本、房间邀请链接/加入房间/跨设备转移 UI 与 `.remote/` 配置，仅保留本机单人/人机/热座对局。
2. **隐私与版权清理**：排除了本地私有存档 `saves/`、运行日志 `logs/`、编译产物 `bin/*.exe`；图标与卡面参考素材取自 [Ark Nova Fan Hub (Ender-Wiggin)](https://arknova.ender-wiggin.com/zh-CN) / [Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)（详见根目录 [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md) 与 [third-party/](../third-party/)，统一存放于 `../web-wasm/static/`，界面默认开启参考站卡面并支持与自绘卡面一键切换）。
3. **跨平台解耦（原生支持 Linux / macOS / Windows，CUDA / ROCm / CPU）**：`runtime/tools/` 全部推理桥接脚本已解除本机盘符、WSL2 与 ROCm 硬编码，默认采用原生 Python 子进程执行，无 GPU 时自动安全回退 CPU。

### 一键启动本地完整版（推荐）
在仓库根目录运行（首次自动从 GitHub Releases 下载并校验 `Arkos 1.9 Universal` / `1.8` 权重，自动编译 Rust 扩展、Go 服务端与 SvelteKit 前端）：
```bash
pip install torch numpy
python scripts/play_local.py --model 1.9-universal --also-18 --device auto --build
# 打开浏览器访问 http://127.0.0.1:18793/play
```

### 目录结构
- `web_src/`：`18793` 最新 SvelteKit 前端源码（含 `Arkos 1.8` / `1.9 Universal` 5 档思考深度与 GPU/CPU 算力模式选择、本地存档管理、完整 25 图与海洋世界交互界面）。
- `go-backend/`：Go 规则与 HTTP 服务端（含 `cmd/arknova` 本地服务与 `cmd/arknova-wasm` 浏览器 WASM 入口）。
- `overlay_src/` & `overlay.json`：`18793` 针对 `Arkos 1.8 / 1.9` 路由与存档管理的 7 个 Go 定制覆盖文件（`scripts/play_local.py --build` 会自动生成本机绝对路径的 `overlay.local.json`）。
- `runtime/tools/`：对接 Python 权威规则引擎与原生（或可选 WSL2）`Arkos 1.8` / `Arkos 1.9 Universal × MacroSearch v4.3 / v4.3-MP` 神经网络推理的桥接 worker（`py_room_worker.py`、`py_u19_wsl_worker.py`、`py_gen4titan_wsl_worker.py` 等）。
- `start_server.py`：精简版仅绑定 `127.0.0.1` 的本机启动脚本（通用一键构建与启动推荐直接使用根目录 [`../scripts/play_local.py`](../scripts/play_local.py)）。

### 与纯静态 GitHub Pages 版（`../web-wasm/`）的区别
| 特性 | GitHub Pages 静态版（`web-wasm/` → `gh-pages`） | 本地完整版（`web-18793/`） |
| :--- | :--- | :--- |
| 部署方式 | 纯静态网页（点开网址即玩，零后端） | 本机运行 Go + 原生 Python/PyTorch/Rust（`scripts/play_local.py` 一键启动） |
| 规则覆盖 | 基础版 + 海洋世界 + 轮抽 + 全 25 图 + 2–4 人 | 同左（外加本地磁盘存档管理与自定义扩展） |
| AI 引擎 | 内置纯 Go WASM 启发式 AI（`legacy-full`，免下载权重、秒开） | 满血 **`Arkos 1.8`（10 图专精）** + **`Arkos 1.9 Universal 600M × MacroSearch v4.3 / v4.3-MP`** |
| 远程联机 | **已完全删除**（引擎与前端双层禁用） | **已完全删除**（仅 `127.0.0.1` 本机游玩） |