# SynapFlow

> *A brain-inspired continuous memory architecture for LLMs combining fast-slow weights, sparse indexing, and asynchronous consolidation.*

**SynapFlow** 致力于探索一个面向 4B 级大语言模型的持续学习系统：在双消费级 GPU（RTX 3090 Ti 24GB + RTX 3080 Ti 12GB）与 256GB 内存的单机平台上，让模型在持续提供服务的同时，将经过验证的经验通过**快慢双权重 + 异步“睡眠”巩固**写入参数，并在**完全关闭历史对话与外部日志**的条件下，分开衡量以下四种核心能力：

- **记忆（Memory）**：跨对话、跨重启保留已确认的新经验；
- **纠错与隔离（Correction & Isolation）**：准确覆盖旧设置而不污染无关项目；
- **程序性迁移（Procedural Transfer）**：面对从未见过的项目或接口，能够先验证线索、防御边界条件，而非盲目猜测。
- **结构生长（Structural Growth）**：当固定容量学习持续失败时，测试新增神经元能否改善泛化并保护旧知识。

> **当前状态**：`Phase 0` — [Brain V0.2 方案](docs/Brain-V0.2.md)已发布，尚未进入代码实现与训练评测阶段。

---

## 更新日志

### 2026-12-29 · Brain V0.2 研究方案

- 新增 [按需生长方案](docs/Brain-V0.2.md)，整合 V0.1 与技术评审。保留纯权重记忆实验，另测稀疏索引与跨项目技能迁移。
- 设计后台候选训练、路由、休眠与修剪流程。首个生长实验计划在单层增加 64 个前馈通道，并与继续训练、增秩和静态扩容比较。
- 补充异步巩固的撤销处理、追平上限、故障恢复与双卡压测计划。新增 G 组，明确分级指标与停止扩容条件。
- 本次仅更新文档。V0.1 原稿和评审保留，训练、压测与效果验证均待实施。

## 架构概览

在冻结的预训练/指令底座权重 `W` 上，挂载两条可独立开关、初始输出为零的低秩适应分支：快速权重 `F` 承接刚刚验证通过的在线更新，慢速权重 `S` 沉淀经过后台“睡眠”巩固的长期记忆。

```text
                        y = W x + B_f(A_f x) + B_s(A_s x)
                                 ▲          ▲
           ┌─────────────────────┘          └─────────────────────┐
           │                                                      │
  ┌────────┴──────────────┐    版本化适配器 & 事件日志     ┌────────┴──────────────┐
  │ 主卡 RTX 3090 Ti 24GB │  ◄──────────────────────────►  │ 副卡 RTX 3080 Ti 12GB │
  │ · 在线推理服务         │       (256GB RAM 交换)         │ · 后台“睡眠”巩固       │
  │ · F 副本有界在线更新   │                                │ · 快照隔离训练候选 S'  │
  │ · 改写/隔离校验后生效  │     请求边界原子版本切换        │ · 回放新增与覆盖事件   │
  └───────────────────────┘                                └───────────────────────┘
```

- **保留原始路径**：关闭 `F`、`S` 及新增分支，验证输出与底座一致。
- **按需生长**：上图展示固定容量路径。V0.2 计划在选定层旁增加可路由的非线性前馈分支，仅在独立验证通过后发布。
- **异步一致性**：后台巩固采用类似数据库 MVCC 快照隔离 + LSM-Tree Compaction 的 5 步交接流程，确保进行中的请求继续使用旧版本与对应 KV Cache，新请求切换至新版本。
- **严格记忆验收**：验收参数记忆时，推理进程**禁止访问经验日志、历史对话与外部知识库**。

---

## 文档索引

| 文档 | 说明 |
|---|---|
| [`docs/Brain-V0.2.md`](docs/Brain-V0.2.md) | **当前方案** · 在线学习、异步巩固、自主神经生长与验证计划 |
| [`docs/Brain-V0.1.md`](docs/Brain-V0.1.md) | 原始研发提案：Brain V0.1 持续学习设计与验证方案（保持原稿只读） |
| [`docs/Brain-V0.1-Evaluation.md`](docs/Brain-V0.1-Evaluation.md) | 深度技术评估与前沿调研报告：Qwen3-4B 结构核验、模块消融建议、在线学习风险、12GB 副卡显存核算（含大词表 CE 避坑）、容量上限与 23 篇文献对标 |

---

## 对照实验设计（A–E 组与生长组 G）

所有对照组共享同一底座、量化/精度设置、评测集以及工具调用与时间预算：

| 实验组 | 允许使用的记忆 | 核心验证问题 |
|---|---|---|
| **A 固定底座** | 无历史信息 | 原模型基线能力 |
| **B 检索增强（RAG）** | 可查相同历史记录 | 外部非参数记忆的上限与成本 |
| **C 快速权重** | 仅 `F`（关闭检索） | 在线更新的记忆、纠错与保持率（含等算力回放对照） |
| **D 双权重** | `F` + `S`（关闭检索） | 后台“睡眠”巩固相比单分支是否带来净收益 |
| **E 混合系统** | `F` + `S` + 检索 | 参数记忆与稀疏索引/检索结合的产品级收益 |
| **G 自主生长** | `F` + `S` + 新增前馈通道（关闭检索） | 对比固定分支、增秩和同容量静态网络，验证动态扩容收益 |

---

## Roadmap

以 [V0.2 第八节](docs/Brain-V0.2.md) 为实施顺序。

- [x] 完成 Brain V0.1 持续学习设计与验证提案
- [x] 完成 Qwen3-4B 配置核验、双卡显存定量核算与前沿文献调研
- [x] 完成 Brain V0.2 自主生长与验证方案
- [ ] **Phase 1 — 环境与显存基线**：两卡压测脚本（副卡对比标准损失与 Liger-Kernel / Cut Cross-Entropy + 梯度检查点 + 8-bit Paged AdamW），实测 `seq=512 → 4096` 峰值
- [ ] **Phase 2 — 可开关双分支与近似等参消融**：基于冻结底座（优先评估官方 `Qwen/Qwen3-4B` Non-Thinking）实现 `F`/`S` 分支与检查点，消融对比 `o_proj (r=128)`、`MLP down_proj (r=64)`、`All-Linear (r=16)`
- [ ] **Phase 3 — 100 条基准与在线更新对比**：可复现数据生成器与无日志独立推理评测，完成 A/B/C 组对比及“单句 1 步 vs 轻量改写增强微批次”对照
- [ ] **Phase 4 — 异步巩固与故障注入**：实现后台巩固进程、事实墓碑/覆盖账本、追平轮次上限、回滚与崩溃恢复测试，完成 D 组等预算回放对照
- [ ] **Phase 5 — 自主生长**：验证单层 64 通道候选、路由、休眠与恢复，完成 G 组对照
- [ ] **Phase 6 — 双轨验证与报告**：分离 Track 1（精确 KV 事实压力测试）与 Track 2（程序性技能与陌生项目查证迁移），结合 256GB RAM 稀疏索引完成 E 组混合闭环、100 → 1k → 10k 扩展实验、24 小时压测与复现报告

---

## 基准硬件与环境

| 组件 | 规格 |
|---|---|
| 目标模型 | `Qwen/Qwen3-4B-Base` / `Qwen/Qwen3-4B`（36 层，`hidden=2560`，GQA 32/8，`vocab=151,936`） |
| 主卡（在线服务 + `F` 更新） | NVIDIA RTX 3090 Ti（24GB VRAM） |
| 副卡（后台巩固 `S'`） | NVIDIA RTX 3080 Ti（12GB VRAM） |
| 系统内存（适配器热库 / 索引 / 缓冲） | 256GB RAM |
| 技术栈计划 | Python、PyTorch、Transformers/PEFT、Liger-Kernel / Cut Cross-Entropy |

---

## 中文 WebUI 快速启动与验收演示（Phase 3）

SynapFlow 在 Phase 3 交付了连接真实 `Qwen/Qwen3-4B (BF16)` 与正式双分支 `F`/`S` 的单用户中文 WebUI，默认仅监听服务器本机 `127.0.0.1:7860`。WebUI 使用独立的演示目录 `/data/synapflow/runs/webui_demo/`（权重、SQLite WAL 账本、检查点完全与正式基准隔离）。

### 启动命令

```bash
export PATH="/data/synapflow/bin:$PATH"
export HF_HOME="/data/synapflow/cache/hf"
export USE_HUB_KERNELS=0
export TRITON_CACHE_DIR="/data/synapflow/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/data/synapflow/cache/inductor"
export TMPDIR="/data/synapflow/tmp"

/data/synapflow/.venv/bin/python scripts/run_webui.py --config configs/phase3.yaml --host 127.0.0.1 --port 7860
```

### 远程 SSH 端口转发访问

在你的本地电脑终端执行：

```bash
ssh -L 7860:127.0.0.1:7860 <user>@<server_ip>
```

然后在本地浏览器打开 `http://127.0.0.1:7860`。

### 端到端体验步骤（“教给模型 → 清空历史 → 闭卷重问 → 更正 → 回滚”）

1. **记录 A 基线**：切至 `A 冻结底座`，用“一键闭卷重测”分别询问相似项目 `aurora-web` 与 `aurora-api`。
2. **确认写入记忆**：切至「记忆写入、管理与纠错」页，先后确认写入 `aurora-web / test_command = pnpm test`（生成 `v1`）与 `aurora-api / test_command = pytest -q`（生成 `v2`）。
3. **清空历史并闭卷对比**：返回对话页点击“清空上下文（不删权重）”，点击“同时对比 A 与 C”，使用未训练过的改写问法确认 `C` 在无历史、无检索条件下读出各自答案。
4. **纠错与隔离**：将 `aurora-web` 更正为 `bun test`（生成 `v3`），闭卷复测 `aurora-web` 与 `aurora-api`；重启 WebUI 进程后再次闭卷验证 `v3` 仍生效。
5. **安全回滚**：在「版本管理与回滚」页回滚至 `v2`，确认 `aurora-web` 恢复至旧值且 `aurora-api` 不受影响。

### 当前已知限制（Phase 3）

- 仅支持单用户本机运行，写入与回滚串行加锁防止并发重复训练。
- 副卡 RTX 3080 Ti 在 Phase 3 保持空闲；「异步睡眠巩固（Phase 4）」与「自主神经生长（Phase 5）」面板仅展示预留接口与真实未启用状态，**不使用模拟曲线**。
- 闭卷验证严格关闭历史与检索；管理页读取 SQLite WAL 账本不会进入闭卷推理路径。

---

## 开源协议

本项目基于 **GNU Affero General Public License v3.0 (AGPL-3.0)** 开源，详见 [`LICENSE`](LICENSE)。
