"""Environment, reproducibility, hardware snapshot, and JSONL helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_sha(repo_dir: str | Path = ".") -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def is_git_dirty(repo_dir: str | Path = ".") -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return True


def query_gpu_mem_info(device_index: int) -> dict[str, Any]:
    """Return both CUDA driver mem_get_info and nvidia-smi device totals/free (aware of other processes)."""
    info: dict[str, Any] = {"device_index": device_index}
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(device_index)
            info["cuda_free_mib"] = round(free_b / (1024**2), 2)
            info["cuda_total_mib"] = round(total_b / (1024**2), 2)
        except Exception as exc:
            info["cuda_mem_info_error"] = str(exc)
    smi_gpus = query_nvidia_smi_gpus()
    # Note: when CUDA_VISIBLE_DEVICES restricts a single process, torch index 0 may map to physical GPU 1.
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    phys_idx = device_index
    if cuda_vis and cuda_vis != "all":
        parts = [p.strip() for p in cuda_vis.split(",") if p.strip()]
        if device_index < len(parts) and parts[device_index].isdigit():
            phys_idx = int(parts[device_index])
    match = next((g for g in smi_gpus if g.get("index") == phys_idx), None)
    if match:
        info["physical_gpu_index"] = phys_idx
        info["smi_total_mib"] = match.get("memory_total_mib")
        info["smi_used_mib"] = match.get("memory_used_mib")
        info["smi_free_mib"] = match.get("memory_free_mib")
    return info


def get_config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_pkg_version(name: str) -> str:
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:
        return "not_installed"


def _read_text_if_exists(path: str) -> str | None:
    p = Path(path)
    try:
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    return None


def query_nvidia_smi_gpus() -> list[dict[str, Any]]:
    fields = [
        "index",
        "name",
        "memory.total",
        "memory.free",
        "memory.used",
        "driver_version",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
        "utilization.gpu",
    ]
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception as exc:
        return [{"error": str(exc)}]

    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields):
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_mib": int(parts[2]),
                "memory_free_mib": int(parts[3]),
                "memory_used_mib": int(parts[4]),
                "driver_version": parts[5],
                "pcie_gen_current": parts[6],
                "pcie_gen_max": parts[7],
                "pcie_width_current": parts[8],
                "pcie_width_max": parts[9],
                "utilization_gpu_pct": parts[10],
            }
        )
    return gpus


def query_cgroup_memory_max() -> str:
    direct = _read_text_if_exists("/sys/fs/cgroup/memory.max")
    if direct is not None:
        return direct
    cgroup_text = _read_text_if_exists("/proc/self/cgroup")
    if cgroup_text:
        for line in cgroup_text.splitlines():
            parts = line.split(":")
            if len(parts) == 3 and parts[2].startswith("/"):
                val = _read_text_if_exists(f"/sys/fs/cgroup{parts[2]}/memory.max")
                if val is not None:
                    return val
    return "unknown"


def query_ulimit_v() -> str:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY:
            return "unlimited"
        return f"soft={soft},hard={hard}"
    except Exception:
        return "unknown"


def collect_hardware_snapshot(repo_dir: str | Path = ".") -> dict[str, Any]:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    disk_root = psutil.disk_usage("/")
    disk_data = psutil.disk_usage("/data") if Path("/data").exists() else None

    return {
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(repo_dir),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gib": round(vm.total / (1024**3), 2),
        "ram_available_gib": round(vm.available / (1024**3), 2),
        "swap_total_gib": round(sm.total / (1024**3), 2),
        "cgroup_memory_max": query_cgroup_memory_max(),
        "ulimit_as": query_ulimit_v(),
        "disk_root_free_gib": round(disk_root.free / (1024**3), 2),
        "disk_data_free_gib": round(disk_data.free / (1024**3), 2) if disk_data else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "packages": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": _safe_pkg_version("transformers"),
            "accelerate": _safe_pkg_version("accelerate"),
            "bitsandbytes": _safe_pkg_version("bitsandbytes"),
            "safetensors": _safe_pkg_version("safetensors"),
            "huggingface-hub": _safe_pkg_version("huggingface-hub"),
            "liger-kernel": _safe_pkg_version("liger-kernel"),
            "triton": _safe_pkg_version("triton"),
            "numpy": _safe_pkg_version("numpy"),
        },
        "gpus": query_nvidia_smi_gpus(),
    }


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
