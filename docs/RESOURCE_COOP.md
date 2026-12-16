# 本机双对话资源协同与防冲突协议（7950X + RX 9070 + WSL2）

> 生效范围：本机同时推进的两个并行工作流：
> - **工作流 A（`u286m` 推理搜索增强）**：计划见 `f:\ark nova ai\U286M_SEARCH_BOOST_PLAN.md`
> - **工作流 B（路线 B：Rust 核心引擎 + Gumbel AlphaZero）**：交接见 `f:\ark nova ai\RUST_GUMBEL_AZ_HANDOFF.md`

---

## 1. 本机物理资源总盘

- **CPU**：AMD Ryzen 9 7950X（16 物理核 / 32 逻辑线程）
- **GPU**：AMD Radeon RX 9070（15.8 GB VRAM，WSL2 ROCm 7.2.1 `bf16`）
- **内存**：主机 32 GB；**WSL2 当前默认上限仅 `15 GiB`**（最大 OOM 风险点！）

---

## 2. 目录与代码零冲突划分（绝对隔离）

| 区域 | 写权限 | 说明 |
| :--- | :--- | :--- |
| `python-marine-draft-20261114/arknova/`（核心规则引擎） | **双方均只读冻结** | 作为路线 B 的 Rust 100% Parity 权威真值源，严禁改动规则代码 |
| `python-marine-draft-20261114/arknova/rl/`（推理搜索新增/升级）、`tools/eval_search_v2.py`、`tests/test_search_v2.py` | **仅工作流 A 可写** | 路线 B 不依赖这些推理搜索脚本 |
| `research/arknova-rs/` 与 `/root/cargo-target/arknova-rs/` | **仅工作流 B 可写** | 工作流 A 绝不触碰 |
| 端口 `8787`、`18793` | **双方严禁触碰** | `18793` 为外部在线推理服务 |

---

## 3. 硬件分时与配额方案（天然互补，零争抢）

### 3.1 当前阶段（工作流 B 处于 Phase 0–1：Rust 编译与规则 Parity，暂不用 GPU）
两个工作流恰好**资源互补**：
- **工作流 B（Rust 编译 / Parity）**：主要吃 CPU 突发与内存，**GPU 占用 0%**。
  - 建议配置：`CARGO_BUILD_JOBS=12`（最多吃 12 线程，给系统与工作流 A 留足余量），`CARGO_TARGET_DIR=/root/cargo-target/arknova-rs`。
- **工作流 A（`u286m` 并发推演搜索）**：主要吃 RX 9070 GPU（`2–6 GB VRAM`）+ 中等 CPU。
  - 强制配额：默认并发 **`≤ 8` workers**（RSS `< 3.5 GiB`），长耗时 `N=100` 评测全程加 **`nice -n 10`**——只要工作流 B 触发 `cargo build` 或测试，Linux 调度器自动优先让渡 CPU 给它；它空闲时工作流 A 自动跑满。

### 3.2 内存防 OOM 硬护栏（15 GiB WSL2 关键保命规则）
- 启动重型多进程任务（多核推演 / 大规模并行 Parity / 并行编译）前，检查 `/proc/meminfo`：
  - 若 `MemAvailable < 4.0 GiB`，暂缓启动或将 worker 数减半。
- **可选一劳永逸提容（推荐用户择机操作一次）**：
  在 `C:\Users\Administrator\.wslconfig` 中设置：
  ```ini
  [wsl2]
  memory=22GB
  swap=8GB
  ```
  （主机 32 GB 内存下给 WSL2 分 22 GB，重启 WSL 后生效，两路同时满载也不会 OOM。）

### 3.3 后续阶段（当工作流 B 进入 Phase 2–3 也需要使用 RX 9070 GPU 时）
在训练根目录建立共享协同锁目录（WSL2）：
```text
/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/.coop_locks/
```
- **重型 GPU 互斥锁（`gpu_heavy.lock`）**：任何预计占用 `> 4 GB VRAM` 或持续 `> 60s` 的 GPU 任务（大规模自博弈训练、长时满载评测），运行前用 Linux `flock -n` 尝试加锁，并在 `status.json` 写入 `{owner, pid, vram_est_gb, started_at, desc}`；拿到锁再跑，拿不到则等待或先做写代码/写单测等轻量工作。
- **纯测速基准防污染**：任一方跑性能吞吐 benchmark（如 30s `dec/s` 测速）前，先检查 `loadavg`（1 分钟负载 `< 6.0`），若对方正在全速编译则短等几十秒再测，保证前后对比数据干净可信。
