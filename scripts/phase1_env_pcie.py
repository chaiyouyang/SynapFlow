#!/usr/bin/env python3
"""Phase 1 Benchmark 1: Host/GPU snapshot, idle vs loaded PCIe, H2D/D2H bandwidth, and adapter transfer latency."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from synapflow.env import (
    append_jsonl,
    collect_hardware_snapshot,
    query_nvidia_smi_gpus,
    utc_now_iso,
)


def _measure_bw(
    device_idx: int,
    n_bytes: int,
    pinned: bool,
    direction: str,
    warmup: int = 3,
    trials: int = 10,
) -> dict[str, Any]:
    device = torch.device(f"cuda:{device_idx}")
    n_elems = n_bytes // 2  # float16
    cpu_t = torch.empty(n_elems, dtype=torch.float16, pin_memory=pinned)
    cpu_t.uniform_(-1.0, 1.0)
    gpu_t = torch.empty(n_elems, dtype=torch.float16, device=device)

    def _once() -> None:
        if direction == "h2d":
            gpu_t.copy_(cpu_t, non_blocking=False)
        else:
            cpu_t.copy_(gpu_t, non_blocking=False)
        torch.cuda.synchronize(device)

    for _ in range(warmup):
        _once()

    times: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _once()
        times.append(time.perf_counter() - t0)

    gib_s = [(n_bytes / (1024**3)) / dt for dt in times]
    gb_s = [(n_bytes / 1e9) / dt for dt in times]
    return {
        "device": device_idx,
        "direction": direction,
        "pinned": pinned,
        "size_mib": round(n_bytes / (1024**2), 2),
        "trials": trials,
        "median_ms": round(float(np.median(times)) * 1000.0, 3),
        "p95_ms": round(float(np.percentile(times, 95)) * 1000.0, 3),
        "median_gb_s": round(float(np.median(gb_s)), 3),
        "median_gib_s": round(float(np.median(gib_s)), 3),
    }


def _measure_concurrent_bw(n_bytes: int, pinned: bool, direction: str, trials: int = 10) -> dict[str, Any]:
    barrier = threading.Barrier(2)
    results: dict[int, dict[str, Any]] = {}

    def _worker(dev_idx: int) -> None:
        device = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(device)
        n_elems = n_bytes // 2
        cpu_t = torch.empty(n_elems, dtype=torch.float16, pin_memory=pinned)
        cpu_t.uniform_(-1.0, 1.0)
        gpu_t = torch.empty(n_elems, dtype=torch.float16, device=device)

        def _once() -> None:
            if direction == "h2d":
                gpu_t.copy_(cpu_t, non_blocking=False)
            else:
                cpu_t.copy_(gpu_t, non_blocking=False)
            torch.cuda.synchronize(device)

        for _ in range(3):
            _once()
        barrier.wait()
        times: list[float] = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _once()
            times.append(time.perf_counter() - t0)
        gb_s = [(n_bytes / 1e9) / dt for dt in times]
        results[dev_idx] = {
            "median_ms": round(float(np.median(times)) * 1000.0, 3),
            "p95_ms": round(float(np.percentile(times, 95)) * 1000.0, 3),
            "median_gb_s": round(float(np.median(gb_s)), 3),
        }

    t0 = threading.Thread(target=_worker, args=(0,))
    t1 = threading.Thread(target=_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    return {
        "direction": direction,
        "pinned": pinned,
        "size_mib": round(n_bytes / (1024**2), 2),
        "gpu0": results[0],
        "gpu1": results[1],
        "aggregate_median_gb_s": round(results[0]["median_gb_s"] + results[1]["median_gb_s"], 3),
    }


def _probe_loaded_pcie() -> list[dict[str, Any]]:
    stop_flag = threading.Event()
    sampled: list[dict[str, Any]] = []

    def _burn(dev_idx: int) -> None:
        device = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(device)
        a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
        cpu = torch.empty(64 * 1024 * 1024, dtype=torch.float16, pin_memory=True)
        gpu = torch.empty(64 * 1024 * 1024, dtype=torch.float16, device=device)
        while not stop_flag.is_set():
            _ = a @ b
            gpu.copy_(cpu, non_blocking=False)
            torch.cuda.synchronize(device)

    threads = [threading.Thread(target=_burn, args=(0,)), threading.Thread(target=_burn, args=(1,))]
    for t in threads:
        t.start()
    time.sleep(1.5)
    sampled = query_nvidia_smi_gpus()
    time.sleep(0.5)
    stop_flag.set()
    for t in threads:
        t.join()
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/phase1/01_env_pcie.jsonl")
    parser.add_argument("--repo-dir", default=".")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    snap = collect_hardware_snapshot(args.repo_dir)
    append_jsonl(out_path, {"record_type": "hardware_snapshot", **snap})
    print(f"[env] GPUs={len(snap['gpus'])}, RAM={snap['ram_total_gib']} GiB, Swap={snap['swap_total_gib']} GiB, cgroup={snap['cgroup_memory_max']}")
    for g in snap["gpus"]:
        print(f"  IDLE GPU{g['index']} ({g['name']}): free={g['memory_free_mib']}/{g['memory_total_mib']} MiB, PCIe gen={g['pcie_gen_current']}(max {g['pcie_gen_max']}), width=x{g['pcie_width_current']}(max x{g['pcie_width_max']})")

    loaded_gpus = _probe_loaded_pcie()
    append_jsonl(out_path, {"record_type": "pcie_loaded_probe", "timestamp_utc": utc_now_iso(), "gpus": loaded_gpus})
    for g in loaded_gpus:
        print(f"  LOAD GPU{g['index']}: PCIe gen={g['pcie_gen_current']}(max {g['pcie_gen_max']}), width=x{g['pcie_width_current']}(max x{g['pcie_width_max']}), util={g['utilization_gpu_pct']}%")

    bw_size = 256 * 1024 * 1024  # 256 MiB
    for dev in (0, 1):
        for pinned in (True, False):
            for direction in ("h2d", "d2h"):
                r = _measure_bw(dev, bw_size, pinned=pinned, direction=direction, warmup=3, trials=10)
                append_jsonl(out_path, {"record_type": "bw_solo", **r})
                print(f"  SOLO gpu{dev} {direction} pinned={pinned}: {r['median_gb_s']} GB/s ({r['median_ms']} ms)")

    for direction in ("h2d", "d2h"):
        r = _measure_concurrent_bw(bw_size, pinned=True, direction=direction, trials=10)
        append_jsonl(out_path, {"record_type": "bw_concurrent", **r})
        print(f"  CONC {direction} pinned=True: gpu0={r['gpu0']['median_gb_s']} GB/s, gpu1={r['gpu1']['median_gb_s']} GB/s, agg={r['aggregate_median_gb_s']} GB/s")

    # Actual BF16 adapter sizes: F (30,670,848 * 2B = 61,341,696 B) and F+S (122,683,392 B)
    for label, n_bytes in (("single_F_bf16", 61_341_696), ("dual_FS_bf16", 122_683_392)):
        for dev in (0, 1):
            for direction in ("h2d", "d2h"):
                r = _measure_bw(dev, n_bytes, pinned=True, direction=direction, warmup=5, trials=20)
                append_jsonl(out_path, {"record_type": "adapter_transfer_latency", "adapter": label, **r})
                print(f"  ADAPTER {label} gpu{dev} {direction}: med={r['median_ms']} ms, p95={r['p95_ms']} ms ({r['median_gb_s']} GB/s)")

    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
