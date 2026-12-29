#!/usr/bin/env python3
"""Phase 2 Suite 2: Dual-branch (F+S resident, single-branch update) VRAM & throughput scaling."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from synapflow.dual_adapter import (
    attach_dual_branches,
    get_branch_params,
    set_dual_state,
    set_trainable_branch,
)
from synapflow.env import (
    append_jsonl,
    get_config_hash,
    get_git_sha,
    is_git_dirty,
    load_yaml,
    query_gpu_mem_info,
    set_deterministic_seed,
    utc_now_iso,
)
from synapflow.losses import compute_loss_by_name
from synapflow.model_utils import (
    build_fixed_length_batch,
    build_optimizer,
    enable_training_checkpointing,
    forward_hidden_states,
    load_frozen_qwen,
    load_tokenizer,
)


def _run_worker(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    place_cfg = cfg["placements"][args.placement]
    seed = int(cfg["seed"])
    chunk_size = int(cfg["defaults"]["chunk_size"])
    warmup_steps = int(cfg["resource_bench"]["warmup_steps"])
    timed_steps = int(cfg["resource_bench"]["timed_steps"])
    lr = float(cfg["optimizer"]["lr"])
    grad_clip = float(cfg["optimizer"]["grad_clip"])

    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = query_gpu_mem_info(args.device)

    t_load0 = time.perf_counter()
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(
        model_id=model_id,
        precision=args.precision,
        device_index=args.device,
        revision=revision,
        attn_implementation=cfg["model"]["attn_implementation"],
    )
    meta = attach_dual_branches(
        model=model,
        placement_name=args.placement,
        target_modules=list(place_cfg["target_modules"]),
        rank=int(place_cfg["rank"]),
        alpha=float(place_cfg["alpha"]),
        seed_f=int(cfg["seed_f"]),
        seed_s=int(cfg["seed_s"]),
        dtype=torch.bfloat16,
    )
    torch.cuda.synchronize(device)
    load_sec = time.perf_counter() - t_load0

    batch = build_fixed_length_batch(
        tokenizer,
        args.seq_len,
        "Project alpha-core updated its test command. What command does project alpha-core use?",
        "Project alpha-core uses pnpm test.",
        device=device,
        all_labels_valid=(args.loss_type == "chunked_fullseq_ce"),
    )

    enable_training_checkpointing(model)
    model.train()
    set_dual_state(model, True, True)
    # Single-branch update while both F and S remain resident
    set_trainable_branch(model, args.train_branch)
    opt_type = cfg["optimizer"]["primary_type"] if args.precision == "bf16" and args.device == 0 else cfg["optimizer"]["secondary_type"]
    opt = build_optimizer(get_branch_params(model, args.train_branch), opt_type=opt_type, lr=lr)

    def _step() -> tuple[float, float, float]:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
        loss = compute_loss_by_name(args.loss_type, h, model.lm_head, batch["labels"], chunk_size=chunk_size)
        lv = float(loss.detach().float().item())
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(get_branch_params(model, args.train_branch), grad_clip).item())
        opt.step()
        torch.cuda.synchronize(device)
        return time.perf_counter() - t0, lv, gn

    torch.cuda.reset_peak_memory_stats(device)
    first_sec, loss_start, gn_first = _step()
    if not (math.isfinite(loss_start) and math.isfinite(gn_first)):
        return {
            "record_type": "phase2_resource_bench",
            "git_sha": get_git_sha(),
            "git_dirty": is_git_dirty(),
            "placement": args.placement,
            "device": args.device,
            "precision": args.precision,
            "loss_type": args.loss_type,
            "train_branch": args.train_branch,
            "seq_len": args.seq_len,
            "status": "non_finite",
            "loss_start": loss_start,
            "grad_norm": gn_first,
        }

    for _ in range(max(0, warmup_steps - 1)):
        _step()

    times = []
    loss_end = loss_start
    for _ in range(timed_steps):
        dt, loss_end, _ = _step()
        times.append(dt)

    med_sec = float(np.median(times))
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**2)
    mem_after = query_gpu_mem_info(args.device)
    rss_mib = psutil.Process().memory_info().rss / (1024**2)

    return {
        "record_type": "phase2_resource_bench",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "config_hash": get_config_hash(cfg),
        "model_revision": revision,
        "seed": seed,
        "placement": args.placement,
        "params_F": meta["params_F"],
        "params_S": meta["params_S"],
        "device": args.device,
        "precision": args.precision,
        "optimizer": opt_type,
        "loss_type": args.loss_type,
        "train_branch": args.train_branch,
        "seq_len": args.seq_len,
        "batch_size": 1,
        "status": "ok",
        "load_sec": round(load_sec, 3),
        "first_step_sec": round(first_sec, 4),
        "median_step_sec": round(med_sec, 4),
        "p95_step_sec": round(float(np.percentile(times, 95)), 4),
        "tok_per_sec": round(args.seq_len / med_sec, 1),
        "loss_start": round(loss_start, 6),
        "loss_end": round(loss_end, 6),
        "peak_allocated_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "mem_before": mem_before,
        "mem_after": mem_after,
        "host_rss_mib": round(rss_mib, 2),
    }


def _spawn(cmd: list[str], fallback: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {**fallback, "status": "crash", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1200:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--out", default="results/phase2/02_resource_bench.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--placement", default="o_proj_r128")
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--loss-type", default="chunked_ce")
    parser.add_argument("--train-branch", default="S")
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    if args.worker:
        try:
            rec = _run_worker(args)
        except torch.cuda.OutOfMemoryError as exc:
            rec = {
                "record_type": "phase2_resource_bench",
                "timestamp_utc": utc_now_iso(),
                "git_sha": get_git_sha(),
                "git_dirty": is_git_dirty(),
                "placement": args.placement,
                "device": args.device,
                "precision": args.precision,
                "loss_type": args.loss_type,
                "train_branch": args.train_branch,
                "seq_len": args.seq_len,
                "status": "oom",
                "error": str(exc)[:500],
            }
        except Exception as exc:
            rec = {
                "record_type": "phase2_resource_bench",
                "timestamp_utc": utc_now_iso(),
                "git_sha": get_git_sha(),
                "git_dirty": is_git_dirty(),
                "placement": args.placement,
                "device": args.device,
                "precision": args.precision,
                "loss_type": args.loss_type,
                "train_branch": args.train_branch,
                "seq_len": args.seq_len,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    cfg = load_yaml(args.config)
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    placements = list(cfg["placements"].keys())
    plan: list[tuple[str, int, str, str, str, int]] = []
    # GPU 1 INT8 default across all 3 placements (512 -> 1024 -> 2048)
    for p in placements:
        for seq in cfg["resource_bench"]["int8_seq_lengths"]:
            plan.append((p, 1, "int8", "chunked_ce", "S", int(seq)))
    # Also verify o_proj_r128 INT8 4096 (expected OOM honestly recorded)
    plan.append(("o_proj_r128", 1, "int8", "chunked_ce", "S", 4096))
    # GPU 1 NF4 fallback at seq=4096 across all 3 placements
    for p in placements:
        for seq in cfg["resource_bench"]["nf4_fallback_seq_lengths"]:
            plan.append((p, 1, "nf4", "chunked_ce", "S", int(seq)))
    # GPU 0 BF16 across all 3 placements (512 -> 1024 -> 2048)
    for p in placements:
        for seq in cfg["resource_bench"]["bf16_seq_lengths"]:
            plan.append((p, 0, "bf16", "chunked_ce", "F", int(seq)))

    for p, dev, prec, lt, br, seq in plan:
        cmd = [
            sys.executable, __file__, "--worker",
            "--config", args.config,
            "--placement", p,
            "--device", str(dev),
            "--precision", prec,
            "--loss-type", lt,
            "--train-branch", br,
            "--seq-len", str(seq),
        ]
        rec = _spawn(cmd, {"record_type": "phase2_resource_bench", "placement": p, "device": dev, "precision": prec, "loss_type": lt, "train_branch": br, "seq_len": seq})
        append_jsonl(out_path, rec)
        ma = rec.get("mem_after", {})
        print(f"  [{p:14s}] gpu{dev} {prec:4s} {br} seq={seq:4d}: {rec.get('status'):4s} med={rec.get('median_step_sec')}s tok/s={rec.get('tok_per_sec')} res={rec.get('peak_reserved_mib')} MiB cuda_free={ma.get('cuda_free_mib')} MiB smi_free={ma.get('smi_free_mib')} MiB")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
