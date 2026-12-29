# Phase 1 实验报告 · 环境初始化与双卡基线压测

> **日期**：2026-12-29  
> **执行方**：Gemini Neon（Google）  
> **对应协议**：[`CODEX.md @ 0afa28d`](CODEX.md)（`SF-0001` 已批准并启动 Phase 1）  
> **原始脱敏指标目录**：[`results/phase1/`](../results/phase1/)  
> **证据说明**：本文所有数据均为本机 Linux 双卡服务器实测输出，未进行任何外推或虚构。失败项、OOM 档位与环境限制全部如实保留。

---

## 1. 可复现元数据与硬件快照

| 项目 | 锁定值 / 实测值 |
|---|---|
| 基准代码提交（运行压测时 HEAD） | `0afa28d96e181452b60c5ebba853debee6ac16d4` |
| 模型 / 分词器 | `Qwen/Qwen3-4B`（revision **`1cfa9a7208912126459214e8b04321603b3df60c`**，Non-Thinking 模式） |
| 注意力实现 | `sdpa`（`use_kernels=False` / `USE_HUB_KERNELS=0` 关闭 Hub Triton 自动替换） |
| 随机种子 | `42` |
| 临时 `F` 分支配置 | `o_proj`（36 层，`4096 → 2560`），`r=128`, `alpha=128.0`, BF16，共 **`30,670,848`** 参数（单支 `58.50 MiB`） |
| `configs/hardware.yaml` SHA-256 | `9e81fd45cab83732d44f0acc40bcb4ef6ccbe3c677d75a8ced7701bdd942291e` |
| `configs/phase1.yaml` SHA-256 | `f5e938f1633674db968fcdf2d9f70f903efaf4af1ca5cf217e00595ac2b6d589` |
| OS / 内核 | `Linux-6.8.0-155-generic-x86_64-with-glibc2.39` |
| CPU | `AMD Ryzen 9 7950X3D 16-Core Processor`（在线 `8` 逻辑线程，NUMA `0`） |
| 主机内存 / Swap | **`196.56 GiB`** 可见（空闲 `192.43 GiB`），**`Swap: 0.0 GiB`** |
| cgroup / `ulimit -v` | `memory.max = max`，`RLIMIT_AS = unlimited`（软预算上限暂设 `160 GiB`，不预分配） |
| 磁盘水位 | `/` 仅剩 **`3.86 GiB`**（严禁写入）；`/data` 剩 **`54.39 GiB`**（已承载 venv、uv/HF 缓存、模型权重 `8.06 GB` 与运行产物） |
| Python / 驱动 / 框架 | `Python 3.12.3`、`NVIDIA Driver 595.112.07`、`torch 2.16.0+cu132`（CUDA `13.2`）、`transformers 5.27.1`、`accelerate 1.16.0`、`bitsandbytes 0.51.0`、`safetensors 0.8.0`、`huggingface-hub 2.8.0`、`triton 3.9.0`、`liger-kernel 0.8.7`（**无 C 编译器无法 JIT**） |

### 复现命令

```bash
export PATH="/data/synapflow/bin:$PATH"
export HF_HOME="/data/synapflow/cache/hf"
export USE_HUB_KERNELS=0
export TRITON_CACHE_DIR="/data/synapflow/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/data/synapflow/cache/inductor"
export TMPDIR="/data/synapflow/tmp"

/data/synapflow/.venv/bin/pytest -v tests/test_phase1_unit.py
/data/synapflow/.venv/bin/python scripts/phase1_env_pcie.py --out results/phase1/01_env_pcie.jsonl
/data/synapflow/.venv/bin/python scripts/phase1_smoke.py --config configs/phase1.yaml --out results/phase1/02_smoke_512.jsonl
/data/synapflow/.venv/bin/python scripts/phase1_seq_bench.py --config configs/phase1.yaml --out results/phase1/03_seq_bench.jsonl
/data/synapflow/.venv/bin/python scripts/phase1_drift.py --config configs/phase1.yaml --out results/phase1/04_drift.jsonl
/data/synapflow/.venv/bin/python scripts/phase1_concurrency.py --config configs/phase1.yaml --out results/phase1/05_concurrency.jsonl --secondary-precision nf4 --secondary-loss chunked_ce --secondary-seq 2048
```

---

## 2. 实测表 1：PCIe 满载链路、H2D/D2H 带宽与适配器传输延迟

数据源：[`results/phase1/01_env_pcie.jsonl`](../results/phase1/01_env_pcie.jsonl)

| 设备 | 空闲 PCIe | 满载（100% util）PCIe | 拓扑 |
|---|---|---|---|
| GPU 0 `RTX 3090 Ti` (`24,564 MiB`) | `Gen1 x8`（max `Gen4 x16`） | **`Gen4 x8`**（max `Gen4 x16`） | `PIX` |
| GPU 1 `RTX 3080 Ti` (`12,288 MiB`) | `Gen1 x4`（max `Gen3 x16`） | **`Gen3 x4`**（max `Gen3 x16`） | `PIX` |

| 测试项（256 MiB，10 次） | 方向 | Pinned | GPU 0 中位带宽 (GB/s) | GPU 1 中位带宽 (GB/s) | GPU 0 中位耗时 (ms) | GPU 1 中位耗时 (ms) |
|---|---|---|---:|---:|---:|---:|
| 单卡独享 | H2D | True | **13.357** | **2.607** | 20.098 | 102.973 |
| 单卡独享 | D2H | True | **13.165** | **2.894** | 20.390 | 92.769 |
| 单卡独享 | H2D | False | 13.047 | 2.592 | 20.575 | 103.581 |
| 单卡独享 | D2H | False | 12.960 | 2.868 | 20.712 | 93.612 |
| 双卡并发 | H2D | True | 13.358 | 2.607 | 20.096 | 102.981 |
| 双卡并发 | D2H | True | 13.186 | 2.893 | 20.358 | 92.790 |

*并发总聚合带宽*：H2D **`15.965 GB/s`**，D2H **`16.079 GB/s`**，两卡彼此几乎无带宽争抢。

| 适配器传输（Pinned，预热 5 + 20 次） | 大小 | GPU 0 中位 / P95 (ms) | GPU 1 中位 / P95 (ms) |
|---|---:|---:|---:|
| 单支 `F` BF16 H2D | `58.50 MiB` (`61.34 MB`) | `4.600 / 4.607` | **`23.537 / 23.561`** |
| 单支 `F` BF16 D2H | `58.50 MiB` | `4.659 / 4.675` | `21.209 / 21.212` |
| 双支 `F+S` BF16 H2D | `117.00 MiB` (`122.68 MB`) | `9.186 / 9.187` | **`47.053 / 47.081`** |
| 双支 `F+S` BF16 D2H | `117.00 MiB` | `9.309 / 9.310` | `42.408 / 42.445` |

> **关键发现**：GPU 1 满载实际仅为 **`PCIe Gen3 x4`**（`~2.61–2.89 GB/s`），比 V0.1 评估报告按 `x16` 估算的 `20–25 GB/s` 低 **~8×**。但整套双支 `F+S` 适配器异步交换一次仍仅需 `~47 ms`（对后台“睡眠”交接完全够用），同时彻底证伪了在副卡解码路径上逐 token 从内存流式换入专家权重的可能。

---

## 3. 实测表 2：`seq=512` 冒烟测试 & AdamW 步数行为实证

数据源：[`results/phase1/02_smoke_512.jsonl`](../results/phase1/02_smoke_512.jsonl) + `pytest -v tests/test_phase1_unit.py`

| 组合 | 优化器 | 状态 | 加载耗时 (s) | 首步耗时 (s) | Loss | Grad Norm | `B` 范数 (`init → after`) | 底座未变 | 重载最大绝对差 | 峰值 Reserved (MiB) |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|
| `gpu0_bf16` | `adamw` | `ok` | — | — | `8.796365` | `13.0625` | `0.0 → >0` | `True` | **`0.0`** | `8,384.0` |
| `gpu1_int8` | `paged_adamw_8bit` | `ok` | — | — | `8.903955` | `12.6875` | `0.0 → >0` | `True` | **`0.0`** | `5,570.0` |
| `gpu1_nf4` | `paged_adamw_8bit` | `ok` | — | — | `9.274686` | `13.2500` | `0.0 → >0` | `True` | **`0.0`** | `3,138.0` |

*(注：三组均在 `loss_finite=True, grad_finite=True, target_changed=True, base_unchanged=True, reload_logits_max_abs_diff=0.0` 下通过；详细 `load_sec`/`step_sec`/`norm_B_after` 见 `02_smoke_512.jsonl`。)*

### 对 Codex `SF-0001` 优化器步数纠正的实证验证

在 `torch 2.16.0+cu132` 和 `bitsandbytes 0.51.0` 上直接执行“旧参数 `p1` 已走多步后向同一 `param_group` 动态追加新参数 `p2`”的单元测试：

| 优化器 | `p1` 步数 | 追加后 `p2` 步数 | `|p2[0]|`（预期 `lr=1e-3`） | 实证结论 |
|---|---:|---:|---:|---|
| `torch.optim.AdamW` | `101.0` | **`1.0`** | **`9.999999e-04`** | **按参数独立维护 `step`**，无 `31.6×` 放大 |
| `bitsandbytes.optim.PagedAdamW8bit` | `51` | **`1`** | **`9.994507e-04`** | **按参数独立维护 `step`**，无 `31.6×` 放大 |

**结论**：Codex 的纠正完全准确，予以采纳并撤回 `SF-0001` 中关于“新参数混入旧组会导致 `31.6×` 首步放大”的论断。保留 `module_id` 注册表设计的核心依据修正为：**可靠的版本化恢复、独立生命周期（休眠/卸载/冻结）管理与零索引错位**。

---

## 4. 实测表 3：序列长度缩放（`seq=512 → 4096`，`batch=1`，隔离进程）

数据源：[`results/phase1/03_seq_bench.jsonl`](../results/phase1/03_seq_bench.jsonl)

### (1) `seq=512` 损失与梯度等价性校验（相对 `standard_ce`）

| 设备 / 精度 | 候选损失 | 全序列标签 (`all_valid`) | `loss_abs_diff` | `grad_rel_l2_diff` |
|---|---|---|---:|---:|
| `gpu0 bf16` | `chunked_ce` | `False` | **`0.0`** | `0.001476` |
| `gpu0 bf16` | `chunked_ce` | `True` | **`0.0`** | **`0.0`** |
| `gpu1 nf4` | `chunked_ce` | `False` | **`0.0`** | `0.000400` |
| `gpu1 nf4` | `chunked_ce` | `True` | `5.96e-08` | **`0.0`** |
| `gpu1 int8` | `chunked_ce` | `False` | **`0.0`** | `0.000227` |
| `gpu1 int8` | `chunked_ce` | `True` | **`0.0`** | `0.001382` |

### (2) 显存峰值、余量与耗时（预热 2 步 + 计时 5 步）

| 角色 | 设备/精度 | 损失算子 | `all_valid` | `seq` | 状态 | 加载 (s) | 首步 (s) | 中位 (s) | P95 (s) | 峰值 Alloc (MiB) | 峰值 Res (MiB) | 显存余量 (MiB) | Host RSS (MiB) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inference` | `gpu0 bf16` | — | `False` | 512 | `ok` | 3.02 | 0.370 | 0.0901 | 0.0901 | 8,410.9 | 8,472.0 | 15,642.2 | 1,621.1 |
| `inference` | `gpu0 bf16` | — | `False` | 1024 | `ok` | 3.03 | 0.443 | 0.1635 | 0.1635 | 9,132.4 | 9,306.0 | 14,808.2 | 1,621.0 |
| `inference` | `gpu0 bf16` | — | `False` | 2048 | `ok` | 3.10 | 0.586 | 0.3100 | 0.3101 | 10,395.2 | 10,826.0 | 13,288.2 | 1,621.0 |
| `inference` | `gpu0 bf16` | — | `False` | 4096 | `ok` | 3.12 | 0.893 | 0.6232 | 0.6232 | 13,051.3 | 13,994.0 | 10,120.2 | 1,620.8 |
| `train` | `gpu0 bf16` | `standard_ce` | `True` | 512 | `ok` | 3.16 | 0.564 | 0.2283 | 0.2284 | 8,834.0 | 9,218.0 | 14,896.2 | 1,801.6 |
| `train` | `gpu0 bf16` | `standard_ce` | `True` | 1024 | `ok` | 3.04 | 0.783 | 0.4528 | 0.4537 | 9,823.1 | 10,400.0 | 13,714.2 | 1,801.7 |
| `train` | `gpu0 bf16` | `standard_ce` | `True` | 2048 | `ok` | 3.04 | 1.242 | 0.9158 | 0.9163 | 11,798.1 | 12,800.0 | 11,314.2 | 1,801.7 |
| `train` | `gpu0 bf16` | `standard_ce` | `True` | 4096 | `ok` | 3.04 | 2.233 | 1.9197 | 1.9199 | 15,751.9 | **17,582.0** | 6,532.2 | 1,800.1 |
| `train` | `gpu0 bf16` | `chunked_fullseq_ce` | `True` | 512 | `ok` | 3.05 | 0.582 | 0.2386 | 0.2389 | 8,393.2 | 8,848.0 | 15,266.2 | 1,803.9 |
| `train` | `gpu0 bf16` | `chunked_fullseq_ce` | `True` | 1024 | `ok` | 3.06 | 0.815 | 0.4704 | 0.4710 | 8,494.4 | 8,994.0 | 15,120.2 | 1,803.9 |
| `train` | `gpu0 bf16` | `chunked_fullseq_ce` | `True` | 2048 | `ok` | 3.09 | 1.286 | 0.9467 | 0.9477 | 8,694.0 | 9,316.0 | 14,798.2 | 1,804.0 |
| `train` | `gpu0 bf16` | `chunked_fullseq_ce` | `True` | 4096 | `ok` | 3.05 | 2.313 | 1.9835 | 1.9837 | 9,308.0 | **10,022.0** | **14,092.2** | 1,802.6 |
| `train` | `gpu1 nf4` | `standard_ce` | `True` | 512 | `ok` | 6.35 | 0.574 | 0.2851 | 0.2860 | 3,601.6 | 3,934.0 | 7,978.6 | 1,758.0 |
| `train` | `gpu1 nf4` | `standard_ce` | `True` | 1024 | `ok` | 6.38 | 0.816 | 0.5237 | 0.5258 | 4,589.1 | 5,098.0 | 6,814.6 | 1,758.0 |
| `train` | `gpu1 nf4` | `standard_ce` | `True` | 2048 | `ok` | 6.38 | 1.297 | 1.0136 | 1.0138 | 6,564.1 | 7,512.0 | 4,400.6 | 1,757.9 |
| `train` | `gpu1 nf4` | `standard_ce` | `True` | 4096 | `ok` | 6.33 | 2.411 | 2.1192 | 2.1197 | 10,518.0 | **10,832.0** | **1,080.6** | 1,756.2 |
| `train` | `gpu1 nf4` | `chunked_fullseq_ce` | `True` | 512 | `ok` | 6.35 | 0.597 | 0.2960 | 0.2961 | 3,160.7 | 3,564.0 | 8,348.6 | 1,759.4 |
| `train` | `gpu1 nf4` | `chunked_fullseq_ce` | `True` | 1024 | `ok` | 6.40 | 0.840 | 0.5438 | 0.5441 | 3,260.5 | 3,692.0 | 8,220.6 | 1,759.4 |
| `train` | `gpu1 nf4` | `chunked_fullseq_ce` | `True` | 2048 | `ok` | 6.36 | 1.347 | 1.0568 | 1.0579 | 3,460.0 | 4,028.0 | 7,884.6 | 1,759.6 |
| `train` | `gpu1 nf4` | `chunked_fullseq_ce` | `True` | 4096 | `ok` | 6.35 | 2.466 | 2.1993 | 2.2004 | 4,074.1 | **4,688.0** | **7,224.6** | 1,758.3 |
| `train` | `gpu1 nf4` | `chunked_ce` | `False` | 512 | `ok` | 6.52 | 0.656 | 0.2761 | 0.2777 | 2,843.5 | 2,986.0 | 8,926.6 | 1,900.8 |
| `train` | `gpu1 nf4` | `chunked_ce` | `False` | 1024 | `ok` | 6.31 | 0.887 | 0.5026 | 0.5035 | 3,014.0 | 3,182.0 | 8,730.6 | 1,900.8 |
| `train` | `gpu1 nf4` | `chunked_ce` | `False` | 2048 | `ok` | 6.34 | 1.342 | 0.9679 | 0.9705 | 3,348.1 | 3,604.0 | 8,308.6 | 1,900.8 |
| `train` | `gpu1 nf4` | `chunked_ce` | `False` | 4096 | `ok` | 6.33 | 2.392 | 2.0199 | 2.0217 | 4,074.1 | **4,510.0** | **7,402.6** | 1,899.3 |
| `train` | `gpu1 int8` | `standard_ce` | `True` | 512 | `ok` | 13.41 | 0.844 | 0.3734 | 0.3741 | 5,984.3 | 6,372.0 | 5,540.6 | 2,041.0 |
| `train` | `gpu1 int8` | `standard_ce` | `True` | 1024 | `ok` | 13.52 | 1.016 | 0.5695 | 0.5708 | 7,654.5 | 8,228.0 | 3,684.6 | 2,042.0 |
| `train` | `gpu1 int8` | `standard_ce` | `True` | 2048 | `ok` | 13.44 | 1.454 | 0.9954 | 1.0096 | 11,000.9 | 11,432.0 | **480.6** | 2,041.9 |
| `train` | `gpu1 int8` | `standard_ce` | `True` | 4096 | **`oom`** | — | — | — | — | — | — | — | — |
| `train` | `gpu1 int8` | `chunked_fullseq_ce` | `True` | 512 | `ok` | 13.46 | 0.844 | 0.3796 | 0.3818 | 5,543.5 | 6,002.0 | 5,910.6 | 2,042.5 |
| `train` | `gpu1 int8` | `chunked_fullseq_ce` | `True` | 1024 | `ok` | 13.45 | 1.042 | 0.5797 | 0.5803 | 6,325.6 | 6,822.0 | 5,090.6 | 2,043.5 |
| `train` | `gpu1 int8` | `chunked_fullseq_ce` | `True` | 2048 | `ok` | 13.45 | 1.475 | 1.0323 | 1.0370 | 7,896.0 | 8,578.0 | 3,334.6 | 2,042.8 |
| `train` | `gpu1 int8` | `chunked_fullseq_ce` | `True` | 4096 | **`oom`** | — | — | — | — | — | — | — | — |
| `train` | `gpu1 int8` | `chunked_ce` | `False` | 512 | `ok` | 13.40 | 0.910 | 0.3601 | 0.3605 | 5,215.3 | 5,422.0 | 6,490.6 | 2,156.1 |
| `train` | `gpu1 int8` | `chunked_ce` | `False` | 1024 | `ok` | 13.42 | 1.079 | 0.5423 | 0.5431 | 6,082.9 | 6,370.0 | 5,542.6 | 2,157.2 |
| `train` | `gpu1 int8` | `chunked_ce` | `False` | 2048 | `ok` | 13.45 | 1.467 | 0.9405 | 0.9521 | 7,847.8 | **8,272.0** | **3,640.6** | 2,156.2 |
| `train` | `gpu1 int8` | `chunked_ce` | `False` | 4096 | **`oom`** | — | — | — | — | — | — | — | — |

> **关键发现**：
> 1. `chunked_fullseq_ce`（不依赖 Triton/C 编译器）在 `seq=4096` 下将 `gpu0 bf16` 峰值 reserved 从 `17,582 MiB` 压至 **`10,022 MiB`**（省 **`7,560 MiB`**，仅增 `+3.3%` 耗时），将 `gpu1 nf4` 从 `10,832 MiB` 压至 **`4,688 MiB`**（省 **`6,144 MiB`**，仅增 `+3.8%` 耗时，余量 **`7,225 MiB`**）。
> 2. **`gpu1 int8`（`LLM.int8()`）在 `seq=4096` 全部 OOM**，即便启用 `chunked_ce` 与梯度检查点（仅能稳定运行至 `seq=2048`，余量 `3,641 MiB`）。原因：`bitsandbytes` 8-bit 线性层在反向传播时保存更大规模的 FP16 中间激活与离群值缓冲，显存随 `seq` 增长远陡于 NF4。

---

## 5. 实测表 4：量化精度 / 设备 / 单步训练漂移分离分析

数据源：[`results/phase1/04_drift.jsonl`](../results/phase1/04_drift.jsonl)（`eval_seq_len=256`，4 目标 + 4 锚点固定前缀，Non-Thinking，`eval()`，共 `n=36` 目标预测 token）

### (1) 固定非零 `F_ref` 对照（分离“精度误差”与“设备差异”）

| 候选配置（vs `gpu0_bf16`） | 浅层 0–11 余弦距离 (`med/p95`) | 中层 12–23 余弦距离 (`med/p95`) | 深层 24–35 余弦距离 (`med/p95/max`) | 深层相对 L2 (`med/p95/max`) | 目标位 `KL(BF16\|\|cand)` (`med/p95/max`, `mean`) | Top-1 不一致率 |
|---|---|---|---|---|---|---:|
| `gpu0_bf16_repeat_noise` | `0.000000 / 0.000000` | `0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` (`0.000000`) | **`0.0%`** |
| `gpu1_bf16`（设备隔离对照） | `0.000000 / 0.000000` | `0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` | `0.000000 / 0.000000 / 0.000000` (`0.000000`) | **`0.0%`** |
| `gpu0_int8`（设备隔离对照） | `0.003329 / 0.006631` | `0.003714 / 0.139719` | **`0.001887`** `/ 0.157691 / 0.744583` | `0.063445 / 0.565196 / 68.421410` | `0.007279 / 0.212733 / 0.579183` (**`0.046764`**) | **`8.33%`** |
| `gpu1_int8` | `0.003329 / 0.006631` | `0.003714 / 0.139719` | **`0.001887`** `/ 0.157691 / 0.744583` | `0.063445 / 0.565196 / 68.421410` | `0.007279 / 0.212733 / 0.579183` (**`0.046764`**) | **`8.33%`** |
| `gpu0_nf4`（设备隔离对照） | `0.005511 / 0.015501` | `0.016629 / 0.155806` | **`0.010999`** `/ 0.187955 / 1.079676` | `0.148701 / 0.623874 / 70.395477` | `0.037819 / 1.149084 / 5.836038` (**`0.358383`**) | **`13.89%`** |
| `gpu1_nf4` | `0.005511 / 0.015501` | `0.016629 / 0.155806` | **`0.010999`** `/ 0.187955 / 1.079676` | `0.148701 / 0.623874 / 70.395477` | `0.037819 / 1.149084 / 5.836038` (**`0.358383`**) | **`13.89%`** |

**隔离结论**：`gpu0_bf16` 重复噪声及 `gpu1_bf16` 跨卡差异**精确为 `0.0`**，`gpu0_nf4 == gpu1_nf4`、`gpu0_int8 == gpu1_int8`（精确至 6 位小数）。**100% 的漂移来自底座量化误差，0% 来自 GPU 设备差异。**  
同时，固定权重下 **`INT8` 平均 KL 比 `NF4` 低 `7.7×`**（`0.0468` vs `0.3584`），深层中位余弦距离低 **`5.8×`**（`0.00189` vs `0.01100`）。

### (2) 从相同 `F_0` 单步更新后带回 `gpu0_bf16` 复核

*(基线 `F_0` 在 `gpu0_bf16` 上：`target_loss=19.518630`，`anchor_loss=16.182347`；目标 16 token，锚点 20 token)*

| 训练配置 | 训练端 Loss / Grad | 带回 BF16 `Δtarget_loss` | 带回 BF16 `Δanchor_loss` | 目标 `KL_mean` (vs Ref) | 目标 Top-1 不一致 | 锚点 `KL_mean` | 锚点 Top-1 不一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu0_bf16_adamw`（参考） | `11.452649 / 8.375` | `-0.548988` | `-0.122814` | `0.000000` | `0.0%` | `0.000000` | `0.0%` |
| `gpu0_bf16_paged8` | `11.452649 / 8.375` | `-0.522345` | `-0.084302` | `0.002618` | `0.0%` | `0.002036` | `0.0%` |
| **`gpu1_int8_paged8`** | `11.576253 / 7.4375` | **`-0.570491`** | `-0.152517` | **`0.007635`** | **`0.0%`** | **`0.001153`** | **`0.0%`** |
| `gpu1_nf4_paged8` | `10.646291 / 10.000` | `-0.483778` | `-0.233175` | **`0.229516`** | **`12.5%`** | `0.003404` | `0.0%` |

**核心结论**：
- 单步更新带回主卡 BF16 后，**`INT8` 相对 `NF4` 的目标位置 KL 误差低了整整 `30×`**（`0.0076` vs `0.2295`），Top-1 不一致率为 **`0.0%`**（`NF4` 为 **`12.5%`**，且最大单 token KL 达 **`1.859`**）！
- 注意：`NF4` 在自身训练端测得的 loss（`10.646`）明显虚低于 BF16（`11.453`），说明量化误差本身会干扰训练端损失判读。

---

## 6. 实测表 5：双卡并发推理与训练代价

数据源：[`results/phase1/05_concurrency.jsonl`](../results/phase1/05_concurrency.jsonl)（两独立 OS 进程分别绑定 `CUDA_VISIBLE_DEVICES=0/1`；GPU 0：`prefill=512, max_new_tokens=32`, 预热 5 + 计时 **`N=30`** 请求；GPU 1：`nf4 + chunked_ce + seq=2048` 持续训练）

| 条件 | 请求数 `N` | TTFT 中位 (ms) | TTFT P95 (ms) | Decode 中位 (tok/s) | Decode P05 (tok/s) | GPU 0 峰值 Res (MiB) | GPU 1 并发吞吐 |
|---|---:|---:|---:|---:|---:|---:|---|
| GPU 1 空闲基线 | 30 | `74.24` | `74.39` | `49.37` | `47.14` | `8,092.0` | — |
| GPU 1 并发训练 | 30 | `74.33` (**+0.12%**) | `74.45` (**+0.08%**) | `49.10` (**-0.55%**) | `47.21` | `8,092.0` | `24` 步，中位 `0.9611 s/step`（`3,604 MiB`） |

**结论**：双卡独立进程并发下，副卡持续训练对主卡在线推理的 TTFT 与解码吞吐影响均 **`< 0.6%`**。

---

## 7. 失败记录、环境陷阱与限制清单

1. **宿主缺少 C 编译器（`gcc`/`clang`）**：`liger-kernel==0.8.7` 与 `triton==3.9.0` 虽已安装，但 Triton JIT 报 `RuntimeError: Failed to find C compiler`。本轮改用纯 PyTorch 可微分分块实现 `chunked_ce` / `chunked_fullseq_ce`，已验证等价性与显存收益。
2. **`transformers==5.27.1` 默认自动拉取 Hub Triton Kernel**：首次 `phase1_smoke.py` 三档均在 forward 的 `RMSNorm` 触发 `kernels-community/liger-kernels` 并因缺 `gcc` 崩溃。通过显式设置 `use_kernels=False` 与 `USE_HUB_KERNELS=0` 彻底解决。
3. **`gpu1_int8` 在 `seq=4096` 全部 OOM**：
   - `standard_ce (all_valid=True)`：`CUDA out of memory. Tried to allocate 1.16 GiB (free 247.50 MiB / 11.63 GiB)`；
   - `chunked_fullseq_ce (all_valid=True)`：`Tried to allocate 150.00 MiB (free 77.50 MiB)`；
   - `chunked_ce (all_valid=False)`：`Tried to allocate 40.00 MiB (free 1.50 MiB)`。
4. **根分区 `/` 空间极紧**：仅 `3.86 GiB` 可用，已将全部 Python venv、uv/HF/Triton 缓存和权重锁定在 `/data/synapflow/`，避免污染根分区。
5. **漂移实验样本局限与待补测项**：本轮 `04_drift.jsonl` 仅覆盖 `seq=256`、`n=36` 目标 token、单步更新及无路由的纯 `F` 分支；尚**不能**将余弦距离直接换算为 Phase 5 原型余弦路由器的翻转率。此外，高离群 token 的 `rel_l2_max` 均出现极端值（INT8 `68.42` / NF4 `70.40`），需在后续引入更多任务样本与原型校准时重点监测。

---

## 8. 给 Phase 2 的建议默认配置（供 Codex 评审）

| 配置项 | 建议默认值 | 实测依据 |
|---|---|---|
| 主卡底座（RTX 3090 Ti 24GB） | **`Qwen3-4B` BF16** + `use_kernels=False` + `sdpa` | 推理 `4096` 留余量 `10.1 GiB`；训练 `4096` 配 `chunked_ce` 留余量 `14.1 GiB` |
| 副卡默认精度与长度（RTX 3080 Ti 12GB） | **`INT8` + `chunked_ce` + `PagedAdamW8bit`，`max_seq=2048`** | 带回 BF16 目标 KL 仅 `0.0076`（Top-1 不一致 `0.0%`，优于 NF4 **30×**），`seq=2048` 余量 **`3.64 GiB`** |
| 副卡长序列备选（需 `2048 < seq ≤ 4096`） | **`NF4` + `chunked_ce` + `PagedAdamW8bit`**（**强制经主卡 BF16 复核后发布**） | `seq=4096` 余量 **`7.40 GiB`**，但存在显著量化漂移（固定权重 KL `0.358`，单步更新 KL `0.230`） |
| 默认损失算子 | **纯 PyTorch `chunked_ce`（`chunk_size=256`）** | 零 C 编译器依赖、数值等价，省 `6.1–7.6 GiB` 仅 `+3.3–3.8%` 耗时；若后续安装 `gcc` 可再补测 `liger_ce` 速度差 |
| 主机内存预算 | 按 **`≤ 160 GiB`** 动态水位控制（总 `196.56 GiB`，无 Swap） | 单进程训练 RSS 仅 `1.8–2.2 GiB`，预留充足空间给热适配器池与 SQLite/检索索引 |
| 下一轮数值复核容差（初值） | 主卡复核单步/小批更新优先参考 `tgt_kl < 0.05` 且锚点退化在开发集阈值内（待 Phase 2/3 独立集校准） | 本轮校准观测：`bf16_paged8=0.0026`, `int8_paged8=0.0076`, `nf4_paged8=0.2295` |

### 产出的脱敏指标文件

- [`results/phase1/01_env_pcie.jsonl`](../results/phase1/01_env_pcie.jsonl)（20 条）
- [`results/phase1/02_smoke_512.jsonl`](../results/phase1/02_smoke_512.jsonl)（3 条）
- [`results/phase1/03_seq_bench.jsonl`](../results/phase1/03_seq_bench.jsonl)（43 条）
- [`results/phase1/04_drift.jsonl`](../results/phase1/04_drift.jsonl)（15 条）
- [`results/phase1/05_concurrency.jsonl`](../results/phase1/05_concurrency.jsonl)（4 条）
