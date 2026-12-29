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

---

## Phase 2 · 正式双分支 F/S、三组近似等参对照、INT8 并发与中层离群排查

> **日期**：2026-12-29  
> **执行方**：Gemini Neon（Google）  
> **对应批复**：[`CODEX.md @ cfe274c`](CODEX.md)（`SF-0002` 批准启动 Phase 2）  
> **干净代码提交（Commit A）**：`34a0803ce47799458bc143e2a91878a5d56ccd06`（**全部 4 套 JSONL 均在 `git_dirty=false` 下采集**；先写入 `/data/synapflow/runs/phase2/out/`，跑完后再拷入 `results/phase2/`）  
> **配置与模型**：`configs/phase2.yaml`（SHA-256 `d37d111d47d0e44386e2f48362f4c4a7d8c6d002d9161b9b8bd7739e26fced37`）、`Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c`（Non-Thinking、`sdpa`、`use_kernels=False`、`seed=42`, `seed_f=42`, `seed_s=1042`）  
> **原始脱敏指标目录**：[`results/phase2/`](../results/phase2/)

### 复现命令（Commit A 干净工作树下）

```bash
export PATH="/data/synapflow/bin:$PATH"
export HF_HOME="/data/synapflow/cache/hf"
export USE_HUB_KERNELS=0
export TRITON_CACHE_DIR="/data/synapflow/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/data/synapflow/cache/inductor"
export TMPDIR="/data/synapflow/tmp"

/data/synapflow/.venv/bin/pytest -v tests/test_phase1_unit.py tests/test_phase2_unit.py
/data/synapflow/.venv/bin/python scripts/phase2_dual_verify.py --config configs/phase2.yaml --out /data/synapflow/runs/phase2/out/01_dual_verify.jsonl
/data/synapflow/.venv/bin/python scripts/phase2_resource_bench.py --config configs/phase2.yaml --out /data/synapflow/runs/phase2/out/02_resource_bench.jsonl
/data/synapflow/.venv/bin/python scripts/phase2_concurrency_int8.py --config configs/phase2.yaml --out /data/synapflow/runs/phase2/out/03_concurrency_int8.jsonl
/data/synapflow/.venv/bin/python scripts/phase2_outlier_and_drift.py --config configs/phase2.yaml --out /data/synapflow/runs/phase2/out/04_outlier_and_drift.jsonl
```

单元测试结果：`6 passed, 1 skipped`（跳过项仍为无 `gcc`/`clang` 的 `liger-kernel` Triton 测试）。

---

### P2 表 1：三组近似等参结构 + `gpu1_int8` 四态矩阵、更新隔离与逐层可加性

数据源：[`results/phase2/01_dual_verify.jsonl`](../results/phase2/01_dual_verify.jsonl)（全部 `git_sha=34a0803`, `git_dirty=false`, `scaling=1.0`）

| 结构 / 设备 | 挂载模块数 | `params_F` / `params_S` | 零初始化四态最大差 (`F/S/FS vs off`) | 训练 `F` 隔离 (`base`/`S`/`S.grad=None`/`opt_S`) | 训练 `S` 隔离 (`base`/`F`/`F.grad=None`/`opt_F`) | 非零逐层可加性 `max_rel_l2` (最差层) | 整网非零四态差异 (`F vs off / S vs off / FS vs F / FS vs S`) |
|---|---:|---:|---|---|---|---|---|
| `bf16 o_proj_r128` | `36` | `30,670,848` × 2 | **`0.0 / 0.0 / 0.0`** | 全 `True` (`loss=[11.584, 10.916]`) | 全 `True` (`loss=[19.905, 15.893]`) | **`2.94e-4`** (`L21.o_proj`) | `14.219 / 8.000 / 6.875 / 12.281` |
| `bf16 down_proj_r64` | `36` | `28,311,552` × 2 | **`0.0 / 0.0 / 0.0`** | 全 `True` (`loss=[11.584, 11.090]`) | 全 `True` (`loss=[20.588, 18.996]`) | **`5.00e-5`** (`L1.down_proj`) | `9.000 / 2.750 / 2.500 / 8.563` |
| `bf16 all_linear_r16` | `252` | `33,030,144` × 2 | **`0.0 / 0.0 / 0.0`** | 全 `True` (`loss=[11.584, 11.072]`) | 全 `True` (`loss=[20.566, 18.786]`) | **`1.85e-4`** (`L2.up_proj`) | `8.688 / 3.250 / 3.250 / 8.875` |
| `int8 o_proj_r128` | `36` | `30,670,848` × 2 | **`0.0 / 0.0 / 0.0`** | 全 `True` (`loss=[11.332, 10.401]`) | 全 `True` (`loss=[21.529, 16.553]`) | **`8.24e-5`** (`L18.o_proj`) | `10.125 / 4.094 / 3.844 / 10.195` |

*(注：逐层可加性在单次前向中捕获每层精确输入 `x`，在相同 `x` 下独立核验 `y_FS ≈ y_base + (y_F - y_base) + (y_S - y_base)`；未对整网 logits 做线性叠加假设。)*

---

### P2 表 2：分片检查点跨进程重载、优化器续训与四类故障拒载

数据源：[`results/phase2/01_dual_verify.jsonl`](../results/phase2/01_dual_verify.jsonl)

| 结构 / 设备 | 跨进程重载四态差 (`off/F/S/FS`) | 续训第 3 步 Loss (`不中断 / 重载`) | `loss3_abs_diff` | 步数 (`不中断 / 重载`) | `weights_exact_match` / `norm_B_diff` | 4 类故障拒载与原状态完好 (`bad_rev / bad_place / missing / corrupt`) |
|---|---|---|---:|---|---|---|
| `bf16 o_proj_r128` | **`0.0 / 0.0 / 0.0 / 0.0`** | `9.402421 / 9.402421` | **`0.0`** | `3.0 / 3.0` | `False` / **`3.06e-5`** | 全 `(True, True)` |
| `bf16 down_proj_r64` | **`0.0 / 0.0 / 0.0 / 0.0`** | `10.222015 / 10.222015` | **`0.0`** | `3.0 / 3.0` | `False` / **`7.46e-5`** | 全 `(True, True)` |
| `bf16 all_linear_r16` | **`0.0 / 0.0 / 0.0 / 0.0`** | `10.233511 / 10.233511` | **`0.0`** | `3.0 / 3.0` | `False` / **`2.49e-5`** | 全 `(True, True)` |
| `int8 o_proj_r128` | **`0.0 / 0.0 / 0.0 / 0.0`** | `8.619901 / 8.619901` | **`0.0`** | `3.0 / 3.0` | `False` / **`1.21e-6`** | 全 `(True, True)` |

> **诚实说明 `weights_exact_match=False`**：CPU 单元测试（[`tests/test_phase2_unit.py`](../tests/test_phase2_unit.py)）中重载续训权重精确逐比特一致；GPU 跨进程续训未启用 `torch.use_deterministic_algorithms(True)`，因此 BF16 反向原子归约引入约 `1e-6 ~ 7.5e-5` 的 1-ULP 级范数尾差，但 `loss3_abs_diff = 0.0` 且优化器步数精确恢复为 `3.0`。四类故障（`bad_revision`、`bad_placement`、`missing_shard`、`corrupt_shard`）在**两阶段校验**下全部抛出 `CheckpointValidationError`，且线上已有 `v1` 权重指纹 100% 未受污染。

---

### P2 表 3：正式双分支（`F+S` 常驻、单支更新）资源缩放压测

数据源：[`results/phase2/02_resource_bench.jsonl`](../results/phase2/02_resource_bench.jsonl)（`batch=1`, `chunked_ce`, 梯度检查点开，`warmup=2, timed=5`，`git_dirty=false`）

| 结构 | 设备/精度 | 更新分支 | `seq` | 状态 | 加载 (s) | 首步 (s) | 中位 (s) | P95 (s) | 吞吐 (tok/s) | 峰值 Alloc (MiB) | 峰值 Res (MiB) | 实时 `cuda_free` / `smi_free` (MiB) | Host RSS (MiB) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `o_proj_r128` | `gpu1 int8` | `S` | 512 | `ok` | 13.81 | 0.918 | 0.3765 | 0.3922 | 1,359.7 | 5,274.6 | 5,476.0 | `5,967.5 / 5,968` | 2,192.1 |
| `o_proj_r128` | `gpu1 int8` | `S` | 1024 | `ok` | 13.60 | 1.093 | 0.5568 | 0.5717 | 1,839.1 | 6,140.0 | 6,420.0 | `5,023.5 / 5,024` | 2,193.3 |
| `o_proj_r128` | `gpu1 int8` | `S` | 2048 | `ok` | 13.70 | 1.491 | **0.9675** | 0.9738 | 2,116.8 | 7,906.1 | **8,348.0** | **`3,095.5 / 3,096`** | 2,194.3 |
| `o_proj_r128` | `gpu1 int8` | `S` | 4096 | **`oom`** | — | — | — | — | — | — | — | — | — |
| `down_proj_r64` | `gpu1 int8` | `S` | 512 | `ok` | 13.69 | 0.950 | 0.3892 | 0.3932 | 1,315.7 | 5,276.1 | 5,362.0 | `6,081.5 / 6,082` | 2,192.7 |
| `down_proj_r64` | `gpu1 int8` | `S` | 1024 | `ok` | 13.76 | 1.124 | 0.5894 | 0.6068 | 1,737.3 | 6,142.9 | 6,248.0 | `5,195.5 / 5,196` | 2,194.5 |
| `down_proj_r64` | `gpu1 int8` | `S` | 2048 | `ok` | 13.76 | 1.548 | **1.0451** | 1.0541 | 1,959.7 | 7,890.2 | **8,194.0** | **`3,249.5 / 3,250`** | 2,193.1 |
| `all_linear_r16` | `gpu1 int8` | `S` | 512 | `ok` | 13.76 | 1.090 | 0.5423 | 0.5585 | 944.2 | 5,338.3 | 5,558.0 | `5,885.5 / 5,886` | 2,202.6 |
| `all_linear_r16` | `gpu1 int8` | `S` | 1024 | `ok` | 13.75 | 1.344 | 0.8048 | 0.8188 | 1,272.4 | 6,247.9 | 6,520.0 | `4,923.5 / 4,924` | 2,208.6 |
| `all_linear_r16` | `gpu1 int8` | `S` | 2048 | `ok` | 13.76 | 1.948 | **1.4014** | 1.4061 | 1,461.4 | 8,037.0 | **8,534.0** | **`2,909.5 / 2,910`** | 2,225.2 |
| `o_proj_r128` | `gpu1 nf4` | `S` | 4096 | `ok` | 6.53 | 2.421 | 2.0487 | 2.0513 | 1,999.3 | 4,132.6 | 4,582.0 | **`6,877.5 / 6,878`** | 1,936.7 |
| `down_proj_r64` | `gpu1 nf4` | `S` | 4096 | `ok` | 6.50 | 2.541 | 2.1807 | 2.1837 | 1,878.3 | 4,128.0 | 4,526.0 | **`6,933.5 / 6,934`** | 1,936.5 |
| `all_linear_r16` | `gpu1 nf4` | `S` | 4096 | `ok` | 6.70 | 2.994 | 2.6219 | 2.6234 | 1,562.2 | 4,252.6 | 4,572.0 | **`6,887.5 / 6,888`** | 1,968.5 |
| `o_proj_r128` | `gpu0 bf16` | `F` | 512 | `ok` | 3.19 | 0.655 | 0.2247 | 0.2249 | 2,279.1 | 8,091.8 | 8,306.0 | `15,469.1 / 15,470` | 1,982.8 |
| `o_proj_r128` | `gpu0 bf16` | `F` | 1024 | `ok` | 3.11 | 0.876 | 0.4376 | 0.4388 | 2,340.2 | 8,278.3 | 8,492.0 | `15,283.1 / 15,284` | 1,982.3 |
| `o_proj_r128` | `gpu0 bf16` | `F` | 2048 | `ok` | 3.21 | 1.318 | 0.8765 | 0.8771 | 2,336.6 | 8,636.4 | 8,954.0 | `14,821.1 / 14,822` | 1,982.7 |
| `down_proj_r64` | `gpu0 bf16` | `F` | 512 | `ok` | 3.13 | 0.685 | 0.2368 | 0.2380 | 2,162.4 | 8,091.3 | 8,148.0 | `15,627.1 / 15,628` | 1,981.8 |
| `down_proj_r64` | `gpu0 bf16` | `F` | 1024 | `ok` | 3.22 | 0.886 | 0.4636 | 0.4640 | 2,209.0 | 8,281.8 | 8,324.0 | `15,451.1 / 15,452` | 1,982.0 |
| `down_proj_r64` | `gpu0 bf16` | `F` | 2048 | `ok` | 3.19 | 1.357 | 0.9239 | 0.9250 | 2,216.7 | 8,637.9 | 8,788.0 | `14,987.1 / 14,988` | 1,980.3 |
| `all_linear_r16` | `gpu0 bf16` | `F` | 512 | `ok` | 3.21 | 0.746 | 0.2985 | 0.3007 | 1,715.1 | 8,124.9 | 8,274.0 | `15,501.1 / 15,502` | 1,991.9 |
| `all_linear_r16` | `gpu0 bf16` | `F` | 1024 | `ok` | 3.25 | 1.018 | 0.5770 | 0.5786 | 1,774.7 | 8,315.3 | 8,466.0 | `15,309.1 / 15,310` | 1,997.3 |
| `all_linear_r16` | `gpu0 bf16` | `F` | 2048 | `ok` | 3.25 | 1.584 | 1.1351 | 1.1359 | 1,804.3 | 8,694.3 | 8,940.0 | `14,835.1 / 14,836` | 2,011.7 |

*(失败档位：`o_proj_r128 gpu1 int8 S seq=4096` → `CUDA out of memory. Tried to allocate 64.00 MiB (13.50 MiB free / 11.63 GiB)`。三组结构在默认 `INT8 @ 2048` 均稳定保留 **`2.84–3.17 GiB` 实时驱动可用显存**；`all_linear_r16` 因挂载 252 个包装层，单步耗时较 `o_proj_r128` 慢 `~45%`（`1.40s` vs `0.97s`）。)*

---

### P2 表 4：默认 `INT8 @ 2048` 双卡并发压测（正式 `F+S` 双分支）

数据源：[`results/phase2/03_concurrency_int8.jsonl`](../results/phase2/03_concurrency_int8.jsonl)（`N=30`, `prefill=512, max_new_tokens=32`, GPU 0 BF16 `F+S` 推理，GPU 1 INT8 `chunked_ce seq=2048` 持续训练 `S`）

| 条件 | TTFT 中位 (ms) | TTFT P95 (ms) | Decode 中位 (tok/s) | Decode P05 (tok/s) | GPU 0 `cuda_free` / `smi_free` (MiB) | GPU 1 并发吞吐与余量 |
|---|---:|---:|---:|---:|---:|---|
| GPU 1 空闲基线 | `76.19` | `76.33` | `46.45` | `43.88` | `15,619.1 / 15,620` | — |
| GPU 1 并发 `INT8 @ 2048` | `76.22` (**+0.04%**) | `76.37` (**+0.05%**) | `45.36` (**-2.35%**) | `43.96` | `15,619.1 / 15,620` | `25` 步，中位 `0.9624 s/step`（`cuda_free=3,093.5 MiB`） |

---

### P2 表 5：分桶单步漂移（直比 `bf16_adamw` 与 `bf16_paged8`，未做 KL 相减）

数据源：[`results/phase2/04_outlier_and_drift.jsonl`](../results/phase2/04_outlier_and_drift.jsonl)（`trained_target`=`4` tok，`untrained_target`=`12` tok，`anchor`=`20` tok）

| 参照（Ref） | 候选（Cand） | `trained_target` (`dL / KL_mean / Top-1`) | `untrained_target` (`dL / KL_mean / Top-1`) | `anchor` (`dL / KL_mean / Top-1`) |
|---|---|---|---|---|
| `gpu0_bf16_adamw` | `gpu0_bf16_paged8` | `-0.738 / 0.002402 / 0/4` | `-0.452 / 0.001758 / 0/12` | `-0.094 / 0.000507 / 0/20` |
| `gpu0_bf16_adamw` | **`gpu1_int8_paged8`** | `-0.842 / 0.012520 / 0/4` | `-0.585 / 0.010860 / 0/12` | `-0.115 / 0.001541 / 0/20` |
| `gpu0_bf16_adamw` | `gpu1_nf4_paged8` | `-0.499 / 0.500043 / 1/4` | `-0.505 / 0.152672 / 1/12` | `-0.256 / 0.003798 / 1/20` |
| `gpu0_bf16_paged8` | `gpu0_bf16_adamw` | `-0.759 / 0.002644 / 0/4` | `-0.481 / 0.001733 / 0/12` | `-0.158 / 0.000528 / 0/20` |
| `gpu0_bf16_paged8` | **`gpu1_int8_paged8`** | `-0.842 / `**`0.005398`**` / 0/4` | `-0.585 / `**`0.008605`**` / 0/12` | `-0.115 / `**`0.001341`**` / 0/20` |
| `gpu0_bf16_paged8` | `gpu1_nf4_paged8` | `-0.499 / `**`0.517765`**` / 1/4` | `-0.505 / `**`0.159519`**` / 1/12` | `-0.256 / 0.003318 / 1/20` |

**直接对照结论**：去掉优化器差异（直比 `gpu0_bf16_paged8`）后，**`INT8` 在 `trained_target` 上比 `NF4` 干净整整 `95.9×`**（KL `0.00540` vs `0.51777`），在 `untrained_target` 上干净 **`18.5×`**，且全部分桶 **`0/36` Top-1 分歧**（`NF4` 为 `3/36`）。

---

### P2 表 6：中层（12–23 层）离群定位与无填充自然/连贯长前缀复测

数据源：[`results/phase2/04_outlier_and_drift.jsonl`](../results/phase2/04_outlier_and_drift.jsonl)（全量 FP32 计算、零裁剪、零分母放大；**全部 `all_finite=True`**）

#### (1) 多套件对比：合成重复填充 vs 无填充自然问答 vs 连贯长前缀

| 精度 | 套件 (`n_samp / n_tok`) | `mid_12_23 max` | `deep_24_35 max` | `L35 max` | 直接汇总 `pooled_p95` | 旧口径 `P95-of-P95` | `min_ref_norm` | 目标+锚点 `KL_mean` | Top-1 分歧 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `int8` | `filler_256` (`8 / 2048`) | **`169.3575`** | `70.7890` | `1.2664` | `0.3582` | `0.5862` | `5.8225` | `0.053744` | `3/36 (8.3%)` |
| `int8` | **`natural_unpadded`** (`8 / 224`) | **`0.3062`** | **`0.2738`** | `0.2738` | **`0.1291`** | `0.1472` | `6.5973` | `0.060140` | `2/36 (5.6%)` |
| `int8` | `coherent_512` (`2 / 995`) | `0.5277` | `0.7554` | `0.5734` | `0.1317` | `0.1608` | `5.8524` | **`0.087959`** | `1/7 (14.3%)` |
| `int8` | `coherent_1024` (`2 / 2007`) | `1.2438` | `1.3287` | `1.3287` | `0.1908` | `0.3203` | `5.7887` | **`0.070661`** | **`0/7 (0.0%)`** |
| `nf4` | `filler_256` (`8 / 2048`) | **`159.9023`** | `63.7648` | `3.6986` | `0.3931` | `0.5783` | `5.8225` | `0.350694` | `5/36 (13.9%)` |
| `nf4` | **`natural_unpadded`** (`8 / 224`) | **`0.4449`** | **`0.9261`** | `0.9261` | **`0.2828`** | `0.3748` | `6.5973` | `0.504515` | `6/36 (16.7%)` |
| `nf4` | `coherent_512` (`2 / 995`) | `0.7659` | `3.2741` | `2.3745` | `0.2460` | `0.3244` | `5.8524` | **`0.831344`** | **`3/7 (42.9%)`** |
| `nf4` | `coherent_1024` (`2 / 2007`) | `1.0790` | `2.9897` | `2.1500` | `0.3272` | `0.4639` | `5.7887` | **`1.144808`** | **`4/7 (57.1%)`** |

#### (2) `#1` 最极端离群位置的逐层追踪（`filler_256`）

- **`INT8` 最极端位置**：`anchor_3`, `pos=157`, **`segment_type=filler`**（`top3` 全部落在 `Layer 16` 的 `filler` 段！）
- **`NF4` 最极端位置**：`anchor_1`, `pos=144`, **`segment_type=filler`**

| 层号 | INT8 `ref_norm` | INT8 `cand_norm` | INT8 `rel_l2` | NF4 `ref_norm` | NF4 `cand_norm` | NF4 `rel_l2` |
|---:|---:|---:|---:|---:|---:|---:|
| `10` | `31.68` | `31.28` | `0.102` | `32.42` | `31.52` | `0.125` |
| `14` | `36.84` | `37.01` | `0.234` | `38.78` | `37.46` | `0.194` |
| `15` | `39.69` | `53.02` | `0.798` | `39.71` | `44.55` | `0.429` |
| **`16`** | **`38.48`** | **`6,523.68`** | **`169.36`** | **`40.77`** | **`6,529.22`** | **`159.90`** |
| `17` | `44.64` | `6,551.98` | `146.62` | `44.22` | `6,593.32` | `148.82` |
| `24` | `98.38` | `6,545.78` | `66.17` | `102.81` | `6,595.78` | `63.76` |
| `30` | `212.53` | `6,552.75` | `30.34` | `220.66` | `6,595.87` | `29.40` |
| `35` | `359.55` | `354.49` | `1.007` | `402.56` | `1,421.08` | `3.700` |

#### (3) 根因定性与对 Phase 3/5 的关键警示

1. **并非分母过小，而是 `Layer 16` 单层爆发的有限幅值尖峰**：`ref_norm` 在 `38–41` 完全正常；在 **`Layer 15 → 16`** 的一步内，重复合成 `filler` token 在量化模型上触发了约 **`6,524–6,529`** 的巨大激活值跳变（`is_finite=True`，与 Transformer 重复前缀上的 massive activation / attention-sink 现象高度一致），随后在 `L17–L30` 恒定维持直至 `L35` 衰减。
2. **移除重复填充后 `160–170×` 异常彻底消失**：`natural_unpadded` 下 INT8 `mid_max` 从 `169.36` 骤降至 **`0.306`**（降 **`553×`**），NF4 从 `159.90` 骤降至 **`0.445`**（降 **`359×`**）；且 `filler_256` 中 `question`/`answer` 段本身并无巨幅跳变（INT8 `answer max=0.313`, `question max=0.215`）。
3. **连贯长上下文对 `NF4` 构成严重风险**：在完全无重复填充的 `coherent_512` / `coherent_1024` 上，**`INT8` 仍稳健**（`KL_mean = 0.088 / 0.071`，`Top-1 = 14.3% / 0.0%`），而 **`NF4` 预测大幅漂移**（`KL_mean = 0.831 / 1.145`，`Top-1` 分歧高达 **`42.9% / 57.1%`**）。后续 Phase 3–5 应进一步谨慎对待 `NF4` 长序列备选，且**绝对禁止在构造基准数据时往前缀塞重复单句填充**。
4. **对 Phase 5 原型余弦路由器的提示**：由于即便无填充的 `coherent_1024` 下 `INT8` 仍有 `L35 rel_l2=1.329`、`cos_dist` 偏大等个别离群位置，Phase 5 的路由器原型须在主卡 BF16 实测分布上复核校准。

### Phase 2 产出文件

- [`results/phase2/01_dual_verify.jsonl`](../results/phase2/01_dual_verify.jsonl)
- [`results/phase2/02_resource_bench.jsonl`](../results/phase2/02_resource_bench.jsonl)
- [`results/phase2/03_concurrency_int8.jsonl`](../results/phase2/03_concurrency_int8.jsonl)
- [`results/phase2/04_outlier_and_drift.jsonl`](../results/phase2/04_outlier_and_drift.jsonl)

---

## Phase 3 · 阶段性实测归档与 V0.3 转向暂停快照

> **日期**：2026-12-29  
> **执行方**：Gemini Neon（Google）  
> **状态**：**已按项目负责人与 Codex 指令正式暂停**（转向 **SynapFlow V0.3 仿生自组织神经网络架构**）。全部 GPU 资源已释放（GPU 0/1 均为 `1 MiB used / 0% util`），全部代码、WebUI 与本地检查点均完整保留，未启动任何新训练。  
> **干净代码提交**：`dc0fdba0f004ad07ff58f11cfe9cf48d527b6083`（全部已归档记录均为 **`git_dirty=false`**）  
> **配置与模型**：`configs/phase3.yaml`（SHA-256 `92dbde9d78b9058c5df9f4e73acada9f1e4b0ffc3c4e8afc6a09f952673b4fdb`）、`Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c`  
> **归档范围**：中文 WebUI 全流程验收 + 5 张实机截图 + 无重复自然长文对照 + A 组 + B 组 + C 组完整 3×4 开发集矩阵 + C 组冠军（`all_linear_r16 + template_plus_anchor, seed=42`）最终集评测。原计划剩余 3 轮多种子/乱序确认（`s1337`、`s42_shuf`、`single_step` final）已按暂停指令终止。

---

### P3 表 1：中文 WebUI 端到端验收演示与独立进程一致性核对

数据源：[`results/phase3/03_webui_acceptance.json`](../results/phase3/03_webui_acceptance.json)（独立目录 `/data/synapflow/runs/webui_demo/`，`git_dirty=false`）

| 验收步骤 | 版本 | `aurora-web` 输出（闭卷） | `aurora-api` 输出（闭卷） | 预期 / 核验 |
|---|---|---|---|---|
| 1. `A` 冻结底座基线 | `v0` | `To identify an **active test command** related to **Aurora-Web**, we need to clarify a few things` | `The **Aurora API** is part of the **Aurora** project, which is a **distributed computing` | 初始无记忆基线 |
| 2. 写入 `v1`、`v2` 后清历史闭卷 | `v2` | `Aurora is a high-performance, scalable, and fault-tolerant distributed computing framework developed by Google. It is` | `Aurora is a distributed computing framework developed by Google, and it is not directly related to the Aurora API. However` | 均 `accepted`；闭卷均**未命中**（`551.3 / 527.4 ms`） |
| 3. 更正 `aurora-web → bun test` 后闭卷 | `v3` | `pnpm test`（预期 `bun test`） | `pnpm test`（预期 `pytest -q`） | 均**未命中**（`102.0 / 95.9 ms`）；真实暴露延迟显现与相似项目串味 |
| 4. **完全重启 WebUI 服务**后闭卷 | `v3` | `pnpm test` | `pnpm test` | 版本与权重持久化一致 |
| 5. **回滚至 `v2`** 后闭卷 | `v2` | `Aurora is a high-performance, scalable, and fault-tolerant distributed computing framework developed by Google. It is` | `Aurora is a distributed computing framework developed by Google, and it is not directly related to the Aurora API. However` | 逐字符恢复至 `v2` |
| 6. 独立进程 `phase3_closed_book_worker.py` 交叉核验 | `v3 / v2` | 与 WebUI 完全一致 | 与 WebUI 完全一致 | **`v3_match=True`, `v2_match=True`** |

**判定分离**：**工程与隔离链路 100% 通过**（流式/停止、清历史不删权重、重启持久化、事务回滚、独立闭卷进程逐字符一致、无检索/历史/缓存泄漏）；**模型单支 `F` 在线学习能力未达可用标准**（在 4 步 `lr=1.5e-4` 下 `v1→v2` 未即时生效，`v3` 才输出 `v1` 的 `pnpm test` 且串味到 `aurora-api`）。

#### 真实中文 WebUI 截图（Playwright + Noto Sans CJK SC 实拍）

- [01_chat_closed_book.png](../docs/assets/phase3/01_chat_closed_book.png)（对话与 A/C 一键闭卷对比）
- [02_memory_ledger.png](../docs/assets/phase3/02_memory_ledger.png)（记忆写入、纠错与 SQLite WAL 账本）
- [03_weights_curves.png](../docs/assets/phase3/03_weights_curves.png)（36 层 `||ΔW_F||₂`、12 步真实损失曲线、更新前后对比）
- [04_gpu_status.png](../docs/assets/phase3/04_gpu_status.png)（双 GPU 实时遥测与 Phase 4/5 预留未启用面板）
- [05_versions_rollback.png](../docs/assets/phase3/05_versions_rollback.png)（`v0→v3` 版本时间线与回滚）

---

### P3 表 2：无重复自然长文对照

数据源：[`results/phase3/01_long_natural.jsonl`](../results/phase3/01_long_natural.jsonl)（48 句互不重复技术句子，首/中/尾 3 位置 × 3 问答 = 每档 `n=9` 样本、`30` 预测 token；*说明*：48 句无重复语料上限为 **`993–997` token**，未达到配置目标 `1780` token，已如实记录。）

| 精度 | 实际长度 (tok) | `n_samp / tok` | `all_finite` | `mid_12_23 max` | `deep_24_35 max` | `pooled_p95` | `kl_mean (tok / samp)` | Top-1 分歧 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `int8` | `480–484` | `9 / 30` | `True` | `0.9292` | `0.4362` | `0.1141` | **`3e-6 / 3e-6`** | **`0/30 (0%)`** |
| `int8` | `934–938` | `9 / 30` | `True` | `0.8391` | `0.6760` | `0.1151` | **`1e-6 / 1e-6`** | **`0/30 (0%)`** |
| `int8` | `993–997` | `9 / 30` | `True` | `0.8998` | `0.7145` | `0.1150` | **`3e-6 / 3e-6`** | **`0/30 (0%)`** |
| `nf4` *(手动参考)* | `480–484` | `9 / 30` | `True` | `0.6578` | `0.8777` | `0.2028` | `0.003816 / 0.003874` | `0/30 (0%)` |
| `nf4` *(手动参考)* | `934–938` | `9 / 30` | `True` | `0.7937` | `0.7871` | `0.2022` | `0.003334 / 0.003622` | `0/30 (0%)` |
| `nf4` *(手动参考)* | `993–997` | `9 / 30` | `True` | `0.7827` | `0.7740` | `0.2016` | `0.000914 / 0.001009` | `0/30 (0%)` |

*(注：本轮使用无重复句子且 `ref_loss ≈ 13.0` 时，`INT8` 相对 `NF4` 的 KL 仍低 **`~300×–3,000×`**，且两者的中层最大相对 L2 均维持在 `< 1.0`，进一步证实 Phase 2 的 `169×` 尖峰由重复合成 `filler` 诱发。)*

---

### P3 表 3：100 条自然无填充基准矩阵（A / B / C 组）

数据源：[`results/phase3/02_bench_100.jsonl`](../results/phase3/02_bench_100.jsonl)（主卡 BF16、关 S、关检索、独立子进程闭卷按事实 1 票聚合；全部 `git_dirty=false`, `rejected=0`, `failed=0`）

| 组别 / 结构 / 策略 | 模板族 | 步数 | 总 / 监督 tok | GPU 秒 | `k=1/10/50/100` 改写曲线 | 最终改写 (`mean / all`) | 原句 | 相似项目 | 纠错 | 最早10条 | 否定 | 未知拒答 (幻觉) | 切回 A |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|---|---:|
| **A 冻结底座** | `eval` | `0` | `0 / 0` | `0.0` | — | **`0.0033 / 0.0000`** | `0.00` | `0.0167` | `0.0000` | `0.0000` | `0.8667` | `0.1333 (0.8667)` | — |
| **B SQLite WAL RAG** | `eval` | `0` | `0 / 0` | `0.0` | — | **`1.0000 / 1.0000`** | **`1.00`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000 (0.0000)`** | — |
| C `o_proj_r128` · `single_step` | `dev` | 122 | `3,189 / 413` | 16.10 | `0.0 / 0.0 / 0.28 / 0.1833` | `0.2733 / 0.18` | `0.33` | `0.3333` | `0.4667` | `0.5000` | `1.0000` | `0.0000 (1.0000)` | `0.05` |
| C `o_proj_r128` · `repeat_raw` | `dev` | 488 | `12,756 / 1,652` | 60.72 | `0.0 / 0.2 / 0.22 / 0.0867` | `0.1533 / 0.09` | `0.22` | `0.0833` | `0.1556` | `0.0667` | `0.0667` | `0.0000 (1.0000)` | `0.05` |
| C `o_proj_r128` · `template_rewrite` | `dev` | 488 | `25,890 / 3,304` | 119.97 | `0.0 / 0.5 / 0.08 / 0.1933` | `0.0400 / 0.04` | `0.04` | `0.0000` | `0.0667` | `0.0000` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C `o_proj_r128` · `template_plus_anchor` | `dev` | 488 | `38,629 / 4,935` | 179.32 | `0.0 / 0.7 / 0.40 / 0.2467` | `0.2667 / 0.17` | `0.30` | `0.2833` | `0.4222` | `0.5000` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C `down_proj_r64` · `single_step` | `dev` | 122 | `3,189 / 413` | 15.86 | `0.0 / 0.2 / 0.32 / 0.2033` | `0.2133 / 0.12` | `0.31` | `0.3167` | `0.2667` | `0.2333` | `1.0000` | `0.0000 (1.0000)` | `0.05` |
| C `down_proj_r64` · `repeat_raw` | `dev` | 488 | `12,756 / 1,652` | 60.03 | `0.0 / 0.5 / 0.30 / 0.0867` | `0.0433 / 0.02` | `0.07` | `0.0000` | `0.0444` | `0.0000` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C `down_proj_r64` · `template_rewrite` | `dev` | 488 | `25,890 / 3,304` | 115.67 | `0.0 / 0.4 / 0.22 / 0.2267` | `0.2333 / 0.13` | `0.32` | `0.2667` | `0.3778` | `0.4000` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C `down_proj_r64` · `template_plus_anchor` | `dev` | 488 | `38,629 / 4,935` | 174.90 | `0.0 / 0.6 / 0.32 / 0.2367` | `0.2533 / 0.19` | `0.31` | `0.2667` | `0.4667` | `0.5000` | `0.0667` | `0.0000 (1.0000)` | `0.05` |
| C `all_linear_r16` · `single_step` | `dev` | 122 | `3,189 / 413` | 24.74 | `0.0 / 0.0 / 0.30 / 0.1833` | `0.2400 / 0.17` | `0.31` | `0.4000` | `0.3111` | `0.2667` | `0.2000` | `0.0000 (1.0000)` | `0.05` |
| C `all_linear_r16` · `repeat_raw` | `dev` | 488 | `12,756 / 1,652` | 93.71 | `0.0 / 0.6 / 0.10 / 0.1100` | `0.0567 / 0.01` | `0.10` | `0.0667` | `0.0889` | `0.0333` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C `all_linear_r16` · `template_rewrite` | `dev` | 488 | `25,890 / 3,304` | 180.14 | `0.0 / 0.4 / 0.32 / 0.2333` | `0.2733 / 0.15` | `0.28` | `0.3333` | `0.3778` | `0.4333` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| C **`all_linear_r16` · `template_plus_anchor`** | `dev` | 488 | `38,629 / 4,935` | 267.21 | `0.0 / 0.6 / 0.32 / 0.2433` | **`0.3167 / 0.29`** | `0.33` | `0.4500` | `0.5333` | `0.6000` | `0.0000` | `0.0000 (1.0000)` | `0.05` |
| **C 冠军 FINAL (`s42`)** | **`eval`** | 488 | `38,629 / 4,935` | **257.89** | `0.0 / 0.7 / 0.30 / 0.2600` | **`0.3300 / 0.33`** | **`0.33`** | **`0.4500`** | **`0.5333`** | **`0.6000`** | **`0.0000`** | **`0.0000 (1.0000)`** | **`0.00`** |

> **关键科学启示（直接支撑转向 V0.3）**：
> 1. **顺序共享权重 LoRA 在线记忆存在严峻瓶颈**：即便最佳组合 `all_linear_r16 + template_plus_anchor` 写入仅 100 条事实、消耗 `257.89 GPU-s`，闭卷改写准确率仅 **`33.0%`**，且否定问答崩至 **`0.0%`**、未知项目拒答从 `13.3%` 崩至 **`0.0%`（100% 过度自信幻觉）**。
> 2. **同句重复（`repeat_raw`）全面有害**：三组结构上 `repeat_raw` 均惨败于 `single_step` 与 `template_plus_anchor`（`4.3%–15.3%`）。
> 3. **结构排名**：`template_plus_anchor` 下 `all_linear_r16 (31.7%) > o_proj_r128 (26.7%) > down_proj_r64 (25.3%)`，且在无锚点时 `down_proj_r64 (23.3%)` 显著优于 `o_proj_r128 (4.0%)`。
> 4. **与检索的巨大鸿沟**：精确 KV 事实记忆上 `B 组 SQLite WAL RAG` 以近零算力拿到 **`100%`** 全满分。这从实测层面强烈支持项目负责人与 Codex 转向 **SynapFlow V0.3（局部自主生长、成熟权重永久冻结、神经连接竞争、自然淘汰与低算力持续学习）**。

### 本地保留资产清单（未删除）

- `/data/synapflow/runs/phase1`（`1.3G`）
- `/data/synapflow/runs/phase2`（`3.6G`）
- `/data/synapflow/runs/phase3_bench`（`16G`，含全部已完成 `k=1/10/50/100` 及纠错检查点）
- `/data/synapflow/runs/webui_demo`（`820M`，含 `v0–v3` 演示检查点与 `demo_ledger.sqlite`）
- `/data/synapflow/runs/phase3_out`（`916K`，原始归档副本）
- 仓库内保留全部 Phase 1–3 代码、单测与中文 WebUI。
