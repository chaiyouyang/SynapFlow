#!/usr/bin/env python3
"""Phase 1 Benchmark 5: Two-process concurrent GPU0 inference vs GPU1 training cost."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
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
from synapflow.losses import compute_loss_by_name
from synapflow.model_utils import (
    build_fixed_length_batch,
    build_optimizer,
    enable_training_checkpointing,
    forward_hidden_states,
    load_frozen_qwen,
    load_tokenizer,
)


def _infer_worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    prefill = int(cfg["concurrency"]["prefill_seq_len"])
    max_new = int(cfg["concurrency"]["max_new_tokens"])
    warmup_n = int(cfg["concurrency"]["warmup_requests"])
    timed_n = int(cfg["concurrency"]["timed_requests"])

    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES restricts this process to physical GPU0
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, "bf16", 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=int(cfg["seed"]),
        dtype=torch.bfloat16,
    )
    model.eval()
    model.config.use_cache = True

    batch = build_fixed_length_batch(
        tokenizer, prefill, "Project alpha-core updated its test command. What command does it use?", "pnpm test", device=device
    )

    def _one_req() -> tuple[float, float]:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=True,
                return_dict=True,
            )
            torch.cuda.synchronize(device)
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            t_dec0 = time.perf_counter()
            for _ in range(max_new - 1):
                o = model(input_ids=next_tok, past_key_values=past, use_cache=True, return_dict=True)
                past = o.past_key_values
                next_tok = o.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize(device)
            dec_sec = time.perf_counter() - t_dec0
        tok_s = (max_new - 1) / max(1e-9, dec_sec)
        return ttft_ms, tok_s

    for _ in range(warmup_n):
        _one_req()

    if args.ready_file:
        Path(args.ready_file).write_text("ready", encoding="utf-8")
    if args.go_file:
        while not Path(args.go_file).exists():
            time.sleep(0.05)

    ttfts, tok_ss = [], []
    t_all0 = time.perf_counter()
    for _ in range(timed_n):
        ttft, tps = _one_req()
        ttfts.append(ttft)
        tok_ss.append(tps)
    wall_sec = time.perf_counter() - t_all0

    rec = {
        "record_type": "concurrency_infer",
        "timestamp_utc": utc_now_iso(),
        "condition": args.condition,
        "prefill_seq_len": prefill,
        "max_new_tokens": max_new,
        "n_warmup": warmup_n,
        "n_requests": timed_n,
        "total_wall_sec": round(wall_sec, 3),
        "ttft_med_ms": round(float(np.median(ttfts)), 2),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
        "ttft_mean_ms": round(float(np.mean(ttfts)), 2),
        "decode_tok_s_med": round(float(np.median(tok_ss)), 2),
        "decode_tok_s_p05": round(float(np.percentile(tok_ss, 5)), 2),
        "decode_tok_s_mean": round(float(np.mean(tok_ss)), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }
    print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)


def _train_worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES=1 maps physical GPU1 -> cuda:0
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, args.secondary_precision, 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=int(cfg["seed"]),
        dtype=torch.bfloat16,
    )
    enable_training_checkpointing(model)
    model.train()
    opt = build_optimizer(get_branch_parameters(model), "paged_adamw_8bit", lr=float(cfg["optimizer"]["lr"]))
    batch = build_fixed_length_batch(
        tokenizer, args.secondary_seq, "Project alpha-core updated its test command.", "pnpm test", device=device
    )

    def _step() -> float:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
        loss = compute_loss_by_name(args.secondary_loss, h, model.lm_head, batch["labels"], chunk_size=int(cfg["seq_bench"]["chunk_size"]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), float(cfg["optimizer"]["grad_clip"]))
        opt.step()
        torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    for _ in range(2):
        _step()
    Path(args.ready_file).write_text("ready", encoding="utf-8")

    steps = 0
    step_times = []
    while not Path(args.stop_file).exists():
        step_times.append(_step())
        steps += 1

    rec = {
        "record_type": "concurrency_train",
        "timestamp_utc": utc_now_iso(),
        "secondary_precision": args.secondary_precision,
        "secondary_loss": args.secondary_loss,
        "secondary_seq_len": args.secondary_seq,
        "steps_completed": steps,
        "median_step_sec": round(float(np.median(step_times)), 4) if step_times else None,
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }
    print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--out", default="results/phase1/05_concurrency.jsonl")
    parser.add_argument("--mode", default="orchestrate")
    parser.add_argument("--condition", default="baseline_idle")
    parser.add_argument("--secondary-precision", default="nf4")
    parser.add_argument("--secondary-loss", default="chunked_ce")
    parser.add_argument("--secondary-seq", type=int, default=2048)
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--go-file", default="")
    parser.add_argument("--stop-file", default="")
    args = parser.parse_args()

    if args.mode == "infer":
        _infer_worker(args)
        return
    if args.mode == "train":
        _train_worker(args)
        return

    cfg = load_yaml(args.config)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    append_jsonl(out_path, {
        "record_type": "concurrency_meta",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "config_hash": get_config_hash(cfg),
        "model_revision": cfg["model"]["model_revision"],
    })

    # Condition 1: GPU0 inference solo
    print("[conc] Condition 1: GPU0 BF16 inference with GPU1 idle...")
    env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    p_base = subprocess.run(
        [sys.executable, __file__, "--mode", "infer", "--config", args.config, "--condition", "baseline_idle"],
        env=env0,
        capture_output=True,
        text=True,
    )
    l_base = next((l for l in reversed(p_base.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if not l_base:
        raise RuntimeError(f"baseline infer failed: {p_base.stderr[-1000:]}")
    rec_base = json.loads(l_base.removeprefix("RESULT_JSON="))
    append_jsonl(out_path, rec_base)
    print(f"  baseline: TTFT med={rec_base['ttft_med_ms']}ms p95={rec_base['ttft_p95_ms']}ms, decode={rec_base['decode_tok_s_med']} tok/s")

    # Condition 2: GPU0 inference concurrent with GPU1 training
    print(f"[conc] Condition 2: GPU0 BF16 inference + GPU1 {args.secondary_precision} ({args.secondary_loss}, seq={args.secondary_seq}) training...")
    r_inf = runs_dir / "conc_inf.ready"
    r_trn = runs_dir / "conc_trn.ready"
    go_f = runs_dir / "conc.go"
    stop_f = runs_dir / "conc.stop"
    for f in (r_inf, r_trn, go_f, stop_f):
        if f.exists():
            f.unlink()

    env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
    proc_inf = subprocess.Popen(
        [sys.executable, __file__, "--mode", "infer", "--config", args.config, "--condition", "concurrent_train", "--ready-file", str(r_inf), "--go-file", str(go_f)],
        env=env0,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_trn = subprocess.Popen(
        [sys.executable, __file__, "--mode", "train", "--config", args.config, "--secondary-precision", args.secondary_precision, "--secondary-loss", args.secondary_loss, "--secondary-seq", str(args.secondary_seq), "--ready-file", str(r_trn), "--stop-file", str(stop_f)],
        env=env1,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    t_wait = time.perf_counter()
    while not (r_inf.exists() and r_trn.exists()):
        if proc_inf.poll() is not None or proc_trn.poll() is not None:
            stop_f.write_text("stop", encoding="utf-8")
            break
        if time.perf_counter() - t_wait > 300:
            stop_f.write_text("stop", encoding="utf-8")
            raise TimeoutError("Timed out waiting for concurrent workers to warm up")
        time.sleep(0.1)

    go_f.write_text("go", encoding="utf-8")
    inf_out, inf_err = proc_inf.communicate(timeout=600)
    stop_f.write_text("stop", encoding="utf-8")
    trn_out, trn_err = proc_trn.communicate(timeout=600)

    l_inf = next((l for l in reversed(inf_out.splitlines()) if l.startswith("RESULT_JSON=")), None)
    l_trn = next((l for l in reversed(trn_out.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if not l_inf:
        raise RuntimeError(f"concurrent infer failed: {inf_err[-1000:]}")
    if not l_trn:
        raise RuntimeError(f"concurrent train failed: {trn_err[-1000:]}")
    rec_inf = json.loads(l_inf.removeprefix("RESULT_JSON="))
    rec_trn = json.loads(l_trn.removeprefix("RESULT_JSON="))
    append_jsonl(out_path, rec_inf)
    append_jsonl(out_path, rec_trn)
    print(f"  concurrent: TTFT med={rec_inf['ttft_med_ms']}ms p95={rec_inf['ttft_p95_ms']}ms, decode={rec_inf['decode_tok_s_med']} tok/s | GPU1 steps={rec_trn['steps_completed']} med={rec_trn['median_step_sec']}s")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
