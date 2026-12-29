#!/usr/bin/env python3
"""Phase 1 Benchmark 2: Isolated seq=512 smoke test (GPU0 BF16, GPU1 INT8, GPU1 NF4)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from synapflow.adapter import (
    attach_temp_f_branch,
    compute_base_weight_fingerprint,
    compute_branch_l2_norm,
    get_branch_parameters,
    load_branch_safetensors,
    save_branch_safetensors,
)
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


def _run_worker(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    attn_impl = cfg["model"]["attn_implementation"]
    seed = int(cfg["seed"])
    rank = int(cfg["temp_adapter"]["rank"])
    alpha = float(cfg["temp_adapter"]["alpha"])
    targets = list(cfg["temp_adapter"]["target_modules"])
    lr = float(cfg["optimizer"]["lr"])
    grad_clip = float(cfg["optimizer"]["grad_clip"])
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.perf_counter()
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(
        model_id=model_id,
        precision=args.precision,
        device_index=args.device,
        revision=revision,
        attn_implementation=attn_impl,
    )
    meta = attach_temp_f_branch(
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

    base_fp_before = compute_base_weight_fingerprint(model)
    norms_init = compute_branch_l2_norm(model)

    batch = build_fixed_length_batch(
        tokenizer=tokenizer,
        seq_len=512,
        prompt_text="Project alpha-core updated its test command. What command does project alpha-core use for tests?",
        target_text="Project alpha-core uses pnpm test.",
        device=device,
        all_labels_valid=False,
    )

    enable_training_checkpointing(model)
    model.train()
    opt_type = cfg["optimizer"]["primary_type"] if args.precision == "bf16" and args.device == 0 else cfg["optimizer"]["secondary_type"]
    opt = build_optimizer(get_branch_parameters(model), opt_type=opt_type, lr=lr, weight_decay=0.0)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
    loss = compute_loss_by_name("chunked_ce", h, model.lm_head, batch["labels"], chunk_size=256)
    loss_val = float(loss.detach().float().item())
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), grad_clip).item())
    opt.step()
    torch.cuda.synchronize(device)
    step_sec = time.perf_counter() - t0

    norms_after = compute_branch_l2_norm(model)
    base_fp_after = compute_base_weight_fingerprint(model)

    # Verify save & reload logits consistency
    model.eval()
    ckpt_path = runs_dir / f"smoke_{args.tag}.safetensors"
    with torch.no_grad():
        logits_before = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
        ).logits[:, -8:, :].detach().float().cpu()
    save_info = save_branch_safetensors(model, ckpt_path)

    # Perturb F then reload saved checkpoint
    for p in get_branch_parameters(model):
        with torch.no_grad():
            p.zero_()
    load_branch_safetensors(model, ckpt_path, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        logits_after = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
        ).logits[:, -8:, :].detach().float().cpu()
    reload_max_abs = float((logits_before - logits_after).abs().max().item())

    return {
        "record_type": "smoke_512",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "config_hash": get_config_hash(cfg),
        "model_revision": revision,
        "seed": seed,
        "tag": args.tag,
        "device": args.device,
        "precision": args.precision,
        "optimizer": opt_type,
        "status": "ok",
        "adapter_meta": meta,
        "load_sec": round(load_sec, 3),
        "step_sec": round(step_sec, 3),
        "loss": round(loss_val, 6),
        "loss_finite": math.isfinite(loss_val),
        "grad_norm": round(grad_norm, 6),
        "grad_finite": math.isfinite(grad_norm),
        "norm_B_init": norms_init["norm_B"],
        "norm_B_after": round(norms_after["norm_B"], 6),
        "target_changed": norms_after["norm_B"] > 0.0,
        "base_unchanged": base_fp_before == base_fp_after,
        "reload_logits_max_abs_diff": reload_max_abs,
        "save_size_bytes": save_info["size_bytes"],
        "save_sha256": save_info["sha256"],
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--out", default="results/phase1/02_smoke_512.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", default="bf16")
    args = parser.parse_args()

    if args.worker:
        try:
            res = _run_worker(args)
        except Exception as exc:
            res = {
                "record_type": "smoke_512",
                "timestamp_utc": utc_now_iso(),
                "tag": args.tag,
                "device": args.device,
                "precision": args.precision,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        print("RESULT_JSON=" + json.dumps(res, ensure_ascii=False), flush=True)
        return

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    cases = [
        ("gpu0_bf16", 0, "bf16"),
        ("gpu1_int8", 1, "int8"),
        ("gpu1_nf4", 1, "nf4"),
    ]
    for tag, dev, prec in cases:
        print(f"[smoke] running {tag} (cuda:{dev}, {prec})...")
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "--config",
                args.config,
                "--tag",
                tag,
                "--device",
                str(dev),
                "--precision",
                prec,
            ],
            capture_output=True,
            text=True,
        )
        line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
        if line:
            rec = json.loads(line.removeprefix("RESULT_JSON="))
        else:
            rec = {
                "record_type": "smoke_512",
                "timestamp_utc": utc_now_iso(),
                "tag": tag,
                "device": dev,
                "precision": prec,
                "status": "crash",
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-1500:],
            }
        append_jsonl(out_path, rec)
        print(f"  -> status={rec['status']}, loss={rec.get('loss')}, grad_norm={rec.get('grad_norm')}, base_ok={rec.get('base_unchanged')}, target_chg={rec.get('target_changed')}, reload_diff={rec.get('reload_logits_max_abs_diff')}, peak_res={rec.get('peak_reserved_mib')} MiB")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
