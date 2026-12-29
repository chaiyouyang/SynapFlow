#!/usr/bin/env python3
"""Phase 1 Benchmark 3: Isolated-subprocess sequence scaling (512 -> 4096) VRAM & timing benchmark."""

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

from synapflow.adapter import attach_temp_f_branch, get_branch_parameters
from synapflow.env import (
    append_jsonl,
    get_config_hash,
    get_git_sha,
    load_yaml,
    set_deterministic_seed,
    utc_now_iso,
)
from synapflow.losses import (
    compute_loss_by_name,
    is_liger_available,
    verify_loss_and_grad_equivalence,
)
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
    attn_impl = cfg["model"]["attn_implementation"]
    seed = int(cfg["seed"])
    rank = int(cfg["temp_adapter"]["rank"])
    alpha = float(cfg["temp_adapter"]["alpha"])
    targets = list(cfg["temp_adapter"]["target_modules"])
    chunk_size = int(cfg["seq_bench"]["chunk_size"])
    warmup_steps = int(cfg["seq_bench"]["warmup_steps"])
    timed_steps = int(cfg["seq_bench"]["timed_steps"])
    lr = float(cfg["optimizer"]["lr"])
    grad_clip = float(cfg["optimizer"]["grad_clip"])

    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024**2)

    t_load0 = time.perf_counter()
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(
        model_id=model_id,
        precision=args.precision,
        device_index=args.device,
        revision=revision,
        attn_implementation=attn_impl,
    )
    attach_temp_f_branch(
        model=model,
        target_modules=targets,
        rank=rank,
        alpha=alpha,
        seed=seed,
        dtype=torch.bfloat16,
        branch_name="F",
    )
    torch.cuda.synchronize(device)
    load_sec = time.perf_counter() - t_load0

    batch = build_fixed_length_batch(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        prompt_text="Project alpha-core updated its test command. What command does project alpha-core use for tests?",
        target_text="Project alpha-core uses pnpm test.",
        device=device,
        all_labels_valid=bool(args.all_labels_valid),
    )

    base_rec: dict[str, Any] = {
        "record_type": "seq_bench",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "config_hash": get_config_hash(cfg),
        "model_revision": revision,
        "seed": seed,
        "role": args.role,
        "device": args.device,
        "precision": args.precision,
        "loss_type": args.loss_type,
        "all_labels_valid": bool(args.all_labels_valid),
        "seq_len": args.seq_len,
        "batch_size": 1,
        "load_sec": round(load_sec, 3),
        "total_vram_mib": round(total_vram_mib, 2),
    }

    proc_rss = psutil.Process()

    if args.role == "inference":
        model.eval()
        model.config.use_cache = True
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=True,
                return_dict=True,
            )
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            _ = model(input_ids=next_tok, past_key_values=out.past_key_values, use_cache=True)
            torch.cuda.synchronize(device)
            first_sec = time.perf_counter() - t0

            for _ in range(warmup_steps):
                o = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=True,
                    return_dict=True,
                )
                nt = o.logits[:, -1:, :].argmax(dim=-1)
                _ = model(input_ids=nt, past_key_values=o.past_key_values, use_cache=True)
                torch.cuda.synchronize(device)

            times = []
            for _ in range(timed_steps):
                ts = time.perf_counter()
                o = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=True,
                    return_dict=True,
                )
                nt = o.logits[:, -1:, :].argmax(dim=-1)
                _ = model(input_ids=nt, past_key_values=o.past_key_values, use_cache=True)
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - ts)

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_res = torch.cuda.max_memory_reserved(device) / (1024**2)
        return {
            **base_rec,
            "status": "ok",
            "first_step_sec": round(first_sec, 4),
            "warmup_steps": warmup_steps,
            "timed_steps": timed_steps,
            "median_step_sec": round(float(np.median(times)), 4),
            "p95_step_sec": round(float(np.percentile(times, 95)), 4),
            "mean_step_sec": round(float(np.mean(times)), 4),
            "peak_allocated_mib": round(peak_alloc, 2),
            "peak_reserved_mib": round(peak_res, 2),
            "device_free_margin_mib": round(total_vram_mib - peak_res, 2),
            "host_rss_mib": round(proc_rss.memory_info().rss / (1024**2), 2),
        }

    # Training role
    enable_training_checkpointing(model)
    model.train()
    opt_type = cfg["optimizer"]["primary_type"] if args.precision == "bf16" and args.device == 0 else cfg["optimizer"]["secondary_type"]
    opt = build_optimizer(get_branch_parameters(model), opt_type=opt_type, lr=lr, weight_decay=0.0)
    base_rec["optimizer"] = opt_type

    def _one_step() -> tuple[float, float, float]:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
        loss = compute_loss_by_name(
            args.loss_type, h, model.lm_head, batch["labels"], chunk_size=chunk_size
        )
        lv = float(loss.detach().float().item())
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), grad_clip).item())
        opt.step()
        torch.cuda.synchronize(device)
        return time.perf_counter() - t0, lv, gn

    torch.cuda.reset_peak_memory_stats(device)
    first_sec, loss_start, grad_norm_first = _one_step()
    if not (math.isfinite(loss_start) and math.isfinite(grad_norm_first)):
        return {
            **base_rec,
            "status": "non_finite",
            "loss_start": loss_start,
            "grad_norm": grad_norm_first,
        }

    for _ in range(max(0, warmup_steps - 1)):
        _one_step()

    times = []
    loss_end = loss_start
    grad_norm_end = grad_norm_first
    for _ in range(timed_steps):
        dt, loss_end, grad_norm_end = _one_step()
        times.append(dt)

    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**2)
    return {
        **base_rec,
        "status": "ok",
        "first_step_sec": round(first_sec, 4),
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "median_step_sec": round(float(np.median(times)), 4),
        "p95_step_sec": round(float(np.percentile(times, 95)), 4),
        "mean_step_sec": round(float(np.mean(times)), 4),
        "loss_start": round(loss_start, 6),
        "loss_end": round(loss_end, 6),
        "grad_norm": round(grad_norm_end, 6),
        "peak_allocated_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "device_free_margin_mib": round(total_vram_mib - peak_res, 2),
        "host_rss_mib": round(proc_rss.memory_info().rss / (1024**2), 2),
    }


def _run_equiv_worker(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    chunk_size = int(cfg["seq_bench"]["chunk_size"])
    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(
        model_id=model_id,
        precision=args.precision,
        device_index=args.device,
        revision=revision,
        attn_implementation=cfg["model"]["attn_implementation"],
    )
    batch = build_fixed_length_batch(
        tokenizer=tokenizer,
        seq_len=512,
        prompt_text="Project alpha-core updated its test command. What command does project alpha-core use for tests?",
        target_text="Project alpha-core uses pnpm test.",
        device=device,
        all_labels_valid=bool(args.all_labels_valid),
    )
    with torch.no_grad():
        h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"]).detach()
    eq = verify_loss_and_grad_equivalence(
        h, model.lm_head, batch["labels"], args.loss_type, chunk_size=chunk_size
    )
    return {
        "record_type": "loss_grad_equivalence",
        "timestamp_utc": utc_now_iso(),
        "device": args.device,
        "precision": args.precision,
        "all_labels_valid": bool(args.all_labels_valid),
        "seq_len": 512,
        "status": "ok",
        **eq,
    }


def _spawn_json(cmd: list[str], fallback: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {
        **fallback,
        "status": "crash",
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-1500:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--out", default="results/phase1/03_seq_bench.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--equiv-worker", action="store_true")
    parser.add_argument("--role", default="train")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--loss-type", default="standard_ce")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--all-labels-valid", action="store_true")
    args = parser.parse_args()

    if args.equiv_worker:
        try:
            rec = _run_equiv_worker(args)
        except Exception as exc:
            rec = {
                "record_type": "loss_grad_equivalence",
                "timestamp_utc": utc_now_iso(),
                "device": args.device,
                "precision": args.precision,
                "candidate_loss_type": args.loss_type,
                "all_labels_valid": bool(args.all_labels_valid),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    if args.worker:
        try:
            rec = _run_worker(args)
        except torch.cuda.OutOfMemoryError as exc:
            rec = {
                "record_type": "seq_bench",
                "timestamp_utc": utc_now_iso(),
                "role": args.role,
                "device": args.device,
                "precision": args.precision,
                "loss_type": args.loss_type,
                "all_labels_valid": bool(args.all_labels_valid),
                "seq_len": args.seq_len,
                "status": "oom",
                "error": str(exc)[:600],
            }
        except Exception as exc:
            rec = {
                "record_type": "seq_bench",
                "timestamp_utc": utc_now_iso(),
                "role": args.role,
                "device": args.device,
                "precision": args.precision,
                "loss_type": args.loss_type,
                "all_labels_valid": bool(args.all_labels_valid),
                "seq_len": args.seq_len,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:600],
            }
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    cfg = load_yaml(args.config)
    seq_lengths = list(cfg["seq_bench"]["seq_lengths"])
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    liger_ok, liger_info = is_liger_available()
    append_jsonl(
        out_path,
        {
            "record_type": "liger_status",
            "timestamp_utc": utc_now_iso(),
            "available": liger_ok,
            "info": liger_info,
        },
    )
    print(f"[seq_bench] liger_available={liger_ok} ({liger_info})")

    loss_types = ["standard_ce", "chunked_ce"]
    if liger_ok:
        loss_types.append("liger_ce")

    # 1. Equivalence checks at seq=512 (both masked & worst-case all-valid labels)
    for dev, prec in ((0, "bf16"), (1, "nf4"), (1, "int8")):
        for lt in [x for x in loss_types if x != "standard_ce"]:
            for all_valid in (False, True):
                cmd = [
                    sys.executable, __file__, "--equiv-worker",
                    "--config", args.config,
                    "--device", str(dev),
                    "--precision", prec,
                    "--loss-type", lt,
                ]
                if all_valid:
                    cmd.append("--all-labels-valid")
                rec = _spawn_json(cmd, {"record_type": "loss_grad_equivalence", "device": dev, "precision": prec, "candidate_loss_type": lt, "all_labels_valid": all_valid})
                append_jsonl(out_path, rec)
                print(f"  [equiv] gpu{dev} {prec} {lt} all_valid={all_valid}: status={rec['status']} loss_diff={rec.get('loss_abs_diff')} grad_rel={rec.get('grad_rel_l2_diff')}")

    # 2. GPU0 BF16 inference baseline
    for seq in seq_lengths:
        cmd = [
            sys.executable, __file__, "--worker",
            "--config", args.config,
            "--role", "inference", "--device", "0", "--precision", "bf16",
            "--loss-type", "none", "--seq-len", str(seq),
        ]
        rec = _spawn_json(cmd, {"record_type": "seq_bench", "role": "inference", "device": 0, "precision": "bf16", "loss_type": "none", "seq_len": seq})
        append_jsonl(out_path, rec)
        print(f"  [infer] gpu0 bf16 seq={seq}: status={rec['status']} med={rec.get('median_step_sec')}s peak_res={rec.get('peak_reserved_mib')} MiB margin={rec.get('device_free_margin_mib')} MiB")

    # 3. Training scaling (standard_ce vs chunked_ce vs liger_ce)
    # Test all_labels_valid=True (worst-case full-seq CE materialization, matches V0.1/V0.2 151,936 vocab stress test)
    # AND realistic masked target CE for best chunked/liger config at seq=4096.
    combos = [
        (0, "bf16", "standard_ce", True),
        (0, "bf16", "chunked_fullseq_ce", True),
        (1, "nf4", "standard_ce", True),
        (1, "nf4", "chunked_fullseq_ce", True),
        (1, "int8", "standard_ce", True),
        (1, "int8", "chunked_fullseq_ce", True),
    ]
    if liger_ok:
        combos.extend([
            (0, "bf16", "liger_ce", True),
            (1, "nf4", "liger_ce", True),
            (1, "int8", "liger_ce", True),
        ])

    for dev, prec, lt, all_valid in combos:
        for seq in seq_lengths:
            cmd = [
                sys.executable, __file__, "--worker",
                "--config", args.config,
                "--role", "train",
                "--device", str(dev),
                "--precision", prec,
                "--loss-type", lt,
                "--seq-len", str(seq),
            ]
            if all_valid:
                cmd.append("--all-labels-valid")
            rec = _spawn_json(cmd, {"record_type": "seq_bench", "role": "train", "device": dev, "precision": prec, "loss_type": lt, "all_labels_valid": all_valid, "seq_len": seq})
            append_jsonl(out_path, rec)
            print(f"  [train] gpu{dev} {prec} {lt} all_valid={all_valid} seq={seq}: status={rec['status']} med={rec.get('median_step_sec')}s peak_alloc={rec.get('peak_allocated_mib')} peak_res={rec.get('peak_reserved_mib')} margin={rec.get('device_free_margin_mib')} MiB")

    # 4. Also measure masked target realistic fact update at seq=4096 on GPU1 NF4 & INT8 with chunked_ce
    for dev, prec, lt in ((1, "nf4", "chunked_ce"), (1, "int8", "chunked_ce")):
        for seq in seq_lengths:
            cmd = [
                sys.executable, __file__, "--worker",
                "--config", args.config,
                "--role", "train",
                "--device", str(dev),
                "--precision", prec,
                "--loss-type", lt,
                "--seq-len", str(seq),
            ]
            rec = _spawn_json(cmd, {"record_type": "seq_bench", "role": "train", "device": dev, "precision": prec, "loss_type": lt, "all_labels_valid": False, "seq_len": seq})
            append_jsonl(out_path, rec)
            print(f"  [train-masked] gpu{dev} {prec} {lt} seq={seq}: status={rec['status']} med={rec.get('median_step_sec')}s peak_res={rec.get('peak_reserved_mib')} margin={rec.get('device_free_margin_mib')} MiB")

    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
