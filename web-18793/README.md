# Ark Nova Web UI（本地单机去联机版 · `Arkos 2.0 4.5B` & `1.9 Universal`）& GitHub Pages 静态 WASM 版

> **在线即玩（纯静态 GitHub Pages · WASM 离线版）**：https://1571379714-creator.github.io/arkos-arknova-ai/  
> *(零后端、免下载权重、秒开全 25 图基础版/海洋世界与内置纯 Go `legacy-full` 启发式 AI；已彻底移除远程联机与隧道功能。)*

## 本目录说明（`web-18793/`）

本目录收录了本地完整版 **双语 AI 原生前端（`zh-CN` / `en-US`）** 与 Go/Python 神经推理桥接源码，接入 **`Arkos 2.0 (4.5B + CRN-RGSC, C*_Uniform)` + `Arkos 1.9 Universal (600M)`** 双引擎架构，并做了以下公开仓库治理与升级：
1. **彻底移除远程联机功能**：不含任何隧道脚本、房间邀请链接/跨设备转移 UI，仅绑定 `127.0.0.1` 供本机单人/人机/热座游玩，并内置严格回环校验与 CORS 防护。
2. **双语适配与完整版卡面图片模式**：支持顶栏实时切换中文/英文界面；内置三套卡面视觉模式——**「新版图片 / Card Art」**（707 张本地 WebP，完整覆盖全部 299 张中英文整卡含补齐的海洋项目 `133–139`、水豚 `561`、海洋版本覆盖与 50×2 张行动卡）、**「原版样式 / Classic」** 与 **「自绘 / Vector」**，统一存放于 `../web-wasm/static/`（`scripts/play_local.py --build` 自动复用）。
3. **AI 教练与复盘体验**：支持实时胜率评估（`evalOnly` / `atSeq`）、盘面推荐高亮、赛后 K 线复盘、移动端竖屏布局与自动 worker 崩溃重建恢复。
4. **隐私与版权清理**：排除私有存档 `saves/`、运行日志 `logs/`、编译产物 `bin/*.exe`；完整素材清单与许可声明见根目录 [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md) 与 [third-party/](../third-party/)。
5. **跨平台解耦（原生支持 Linux / macOS / Windows，CUDA / ROCm / CPU）**：`runtime/tools/` 全部推理桥接脚本已解除本机盘符、WSL2 与 ROCm 硬编码，默认采用原生 Python 子进程执行，无 GPU 时自动安全回退 CPU。

### 一键启动本地完整版（推荐）
在仓库根目录运行（首次自动从 GitHub Releases 下载并校验 `Arkos 2.0 (4.5B Multi-Head)` 与 `Arkos 1.9 Universal` 权重，自动编译 Rust 扩展、Go 服务端与 SvelteKit 前端）：
```bash
pip install torch numpy
python scripts/play_local.py --device auto --port 18793 --build
# 打开浏览器访问 http://127.0.0.1:18793/play
```

### 智能路由规则
- **双人海洋世界轮抽全 25 图标准局（含对称/异图与任意推广卡）** → 自动路由至 **`Arkos 2.0 v4 (4.5B + CRN-RGSC)` + `MacroSearch v4.3 (C*_Uniform: tam=0, soft=2, dsc=True)` + 零泄漏 `V_obs` (`ECE=1.43%`)**（5 档深度：`low` / `medium` / `high` / `max` / `ultra`，`--enable-belief` 可选启用 `Learned BeliefNet V1`）。
- **其余全部模式（3–4 人全模式、2P 基础版 / 非轮抽 / 和平模式）** → 自动路由至 **`Arkos 1.9 Universal 600M` + `MacroSearch v4.3`（2P）/ `v4.3-MP`（3P/4P 1-ply）**。

### 目录结构
- `web_src/`：双语（`zh-CN` / `en-US`）SvelteKit 前端源码（含 3 套卡面风格切换、AI 实时教练与赛后复盘、5 档思考深度、GPU/CPU 算力切换、本地存档管理、完整 25 图与海洋世界交互界面）。
- `go-backend/`：已同步全游戏规则审计修复的 Go 规则与 HTTP 服务端（含 `cmd/arknova` 本地服务与 `cmd/arknova-wasm` 浏览器 WASM 入口）。
- `overlay_src/`：针对 `Arkos 2.0 + 1.9 Universal` 路由、AI 教练接口、回环安全加固与存档管理的 8 个 Go 覆盖文件（`scripts/play_local.py --build` 自动生成本机路径的 `overlay.local.json`）。
- `runtime/arknova/` & `runtime/data/`：已同步全部规则与数据审计修复（含 Issue #2/#3）的 Python 规则运行库（与 `arknova-rs/` 及 `macro-search/v43-mp/` 严格 0-diff 对齐）。
- `runtime/tools/`：原生跨平台神经网络桥接 worker（`py_room_worker.py`、`py_arkos20_wsl_worker.py`、`py_u19_wsl_worker.py`、`py_match_analytics.py`）。

### 与纯静态 GitHub Pages 版（`../web-wasm/`）的区别
| 特性 | GitHub Pages 静态版（`web-wasm/` → `gh-pages`） | 本地完整版（`web-18793/`） |
| :--- | :--- | :--- |
| 部署方式 | 纯静态网页（点开网址即玩，零后端） | 本机运行 Go + 原生 Python/PyTorch/Rust（`scripts/play_local.py` 一键启动） |
| 规则覆盖 | 基础版 + 海洋世界 + 轮抽 + 全 25 图 + 2–4 人 | 同左（外加本地磁盘存档管理、复盘分析与 AI 提示） |
| AI 引擎 | 内置纯 Go WASM 启发式 AI（`legacy-full`，免下载权重、秒开） | 满血 **`Arkos 2.0 (4.5B + BeliefNet V1)`** + **`Arkos 1.9 Universal 600M × MacroSearch v4.3-MP`** |
| 远程联机 | **已完全删除**（引擎与前端双层禁用） | **已完全删除**（仅 `127.0.0.1` 本机游玩） |
