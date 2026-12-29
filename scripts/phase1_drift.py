#!/usr/bin/env python3
"""Phase 1 Benchmark 4: Separate precision vs device vs training drift analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from synapflow.adapter import (
    attach_temp_f_branch,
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

TARGET_PROMPTS = [
    ("Project alpha-core updated its test command. What command does project alpha-core use?", "pnpm test"),
    ("Which test runner is configured for alpha-core right now?", "pnpm test"),
    ("Project beta-api migrated its linter. What linter does beta-api run?", "ruff check"),
    ("State the current build tool for project gamma-web.", "vite build"),
]

ANCHOR_PROMPTS = [
    ("What is the test command for unrelated project delta-legacy?", "npm test"),
    ("Explain in one sentence what a Python virtual environment does.", "It isolates installed Python packages per project."),
    ("What is the capital of France?", "Paris."),
    ("Compute 17 * 6.", "102"),
]


def _make_eval_batches(tokenizer: Any, seq_len: int, device: torch.device) -> list[dict[str, Any]]:
    batches = []
    for idx, (p, t) in enumerate(TARGET_PROMPTS):
        b = build_fixed_length_batch(tokenizer, seq_len, p, t, device=device, all_labels_valid=False)
        batches.append({"kind": "target", "idx": idx, **b})
    for idx, (p, t) in enumerate(ANCHOR_PROMPTS):
        b = build_fixed_length_batch(tokenizer, seq_len, p, t, device=device, all_labels_valid=False)
        batches.append({"kind": "anchor", "idx": idx, **b})
    return batches


def _capture_layers_and_target_logits(
    model: torch.nn.Module,
    batches: list[dict[str, Any]],
) -> tuple[dict[int, torch.Tensor], torch.Tensor, list[int]]:
    """Run eval forward capturing layer output hidden states (CPU fp16/bf16) and target-position logits."""
    captured_layers: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(model.model.layers))}
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured_layers[layer_idx].append(hs.detach().float().cpu())
        return _hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(_make_hook(i)))

    target_logits_list: list[torch.Tensor] = []
    n_target_tokens: list[int] = []
    try:
        model.eval()
        with torch.no_grad():
            for b in batches:
                h = forward_hidden_states(model, b["input_ids"], b["attention_mask"])
                # Target positions shifted by 1 for next-token prediction
                shift_h = h[:, :-1, :].reshape(-1, h.size(-1))
                shift_l = b["labels"][:, 1:].reshape(-1)
                mask = shift_l != -100
                t_logits = model.lm_head(shift_h[mask]).detach().float().cpu()
                target_logits_list.append(t_logits)
                n_target_tokens.append(int(mask.sum().item()))
    finally:
        for hk in hooks:
            hk.remove()

    # Concatenate across batches: [sum_tokens, hidden]
    layer_tensors = {i: torch.cat(captured_layers[i], dim=1).squeeze(0) for i in range(len(captured_layers))}
    all_target_logits = torch.cat(target_logits_list, dim=0)
    return layer_tensors, all_target_logits, n_target_tokens


def _compare_layer_tensors(
    ref_layers: dict[int, torch.Tensor],
    cand_layers: dict[int, torch.Tensor],
) -> dict[str, Any]:
    per_layer = []
    for i in sorted(ref_layers.keys()):
        r = ref_layers[i]
        c = cand_layers[i]
        # Cosine distance = 1 - cos_sim per token
        cos_sim = F.cosine_similarity(r, c, dim=-1, eps=1e-8)
        cos_dist = (1.0 - cos_sim).numpy()
        rel_l2 = ((r - c).norm(dim=-1) / (r.norm(dim=-1) + 1e-8)).numpy()
        per_layer.append(
            {
                "layer": i,
                "cos_dist_med": round(float(np.median(cos_dist)), 6),
                "cos_dist_p95": round(float(np.percentile(cos_dist, 95)), 6),
                "cos_dist_max": round(float(np.max(cos_dist)), 6),
                "rel_l2_med": round(float(np.median(rel_l2)), 6),
                "rel_l2_p95": round(float(np.percentile(rel_l2, 95)), 6),
                "rel_l2_max": round(float(np.max(rel_l2)), 6),
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "cos_dist_med": round(float(np.median([x["cos_dist_med"] for x in subset])), 6),
            "cos_dist_p95": round(float(np.percentile([x["cos_dist_p95"] for x in subset], 95)), 6),
            "cos_dist_max": round(float(np.max([x["cos_dist_max"] for x in subset])), 6),
            "rel_l2_med": round(float(np.median([x["rel_l2_med"] for x in subset])), 6),
            "rel_l2_p95": round(float(np.percentile([x["rel_l2_p95"] for x in subset], 95)), 6),
            "rel_l2_max": round(float(np.max([x["rel_l2_max"] for x in subset])), 6),
        }

    return {
        "shallow_0_11": _agg(per_layer[0:12]),
        "mid_12_23": _agg(per_layer[12:24]),
        "deep_24_35": _agg(per_layer[24:36]),
        "final_layer_35": per_layer[-1],
        "overall_max_cos_dist": round(float(max(x["cos_dist_max"] for x in per_layer)), 6),
        "overall_max_rel_l2": round(float(max(x["rel_l2_max"] for x in per_layer)), 6),
        "per_layer": per_layer,
    }


def _logit_kl_and_top1(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(cand_logits.float(), dim=-1)
    kl_per_tok = (p * (log_p - log_q)).sum(dim=-1).numpy()
    top1_disagree = (ref_logits.argmax(dim=-1) != cand_logits.argmax(dim=-1)).float().mean().item()
    return {
        "kl_med": round(float(np.median(kl_per_tok)), 6),
        "kl_p95": round(float(np.percentile(kl_per_tok, 95)), 6),
        "kl_max": round(float(np.max(kl_per_tok)), 6),
        "kl_mean": round(float(np.mean(kl_per_tok)), 6),
        "top1_disagree_rate": round(float(top1_disagree), 6),
        "num_tokens": int(ref_logits.size(0)),
    }


def _eval_loss_and_logits(
    model: torch.nn.Module, batches: list[dict[str, Any]]
) -> dict[str, Any]:
    model.eval()
    target_losses, anchor_losses = [], []
    target_logits, anchor_logits = [], []
    with torch.no_grad():
        for b in batches:
            h = forward_hidden_states(model, b["input_ids"], b["attention_mask"])
            shift_h = h[:, :-1, :].reshape(-1, h.size(-1))
            shift_l = b["labels"][:, 1:].reshape(-1)
            mask = shift_l != -100
            logits = model.lm_head(shift_h[mask]).detach().float().cpu()
            loss = float(F.cross_entropy(logits, shift_l[mask].cpu(), reduction="mean").item())
            if b["kind"] == "target":
                target_losses.append(loss)
                target_logits.append(logits)
            else:
                anchor_losses.append(loss)
                anchor_logits.append(logits)
    return {
        "target_loss": float(np.mean(target_losses)),
        "anchor_loss": float(np.mean(anchor_losses)),
        "target_logits": torch.cat(target_logits, dim=0),
        "anchor_logits": torch.cat(anchor_logits, dim=0),
    }


def _worker_prepare_ref(cfg: dict[str, Any], runs_dir: Path) -> None:
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, "bf16", 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=seed,
        dtype=torch.bfloat16,
    )
    # Save initial F0
    save_branch_safetensors(model, runs_dir / "drift_F0.safetensors")

    # Train reference non-zero F_ref for fixed-weight drift tests
    enable_training_checkpointing(model)
    model.train()
    opt = build_optimizer(get_branch_parameters(model), "adamw", lr=float(cfg["optimizer"]["lr"]))
    batch = build_fixed_length_batch(
        tokenizer, 256, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device=device
    )
    for _ in range(int(cfg["drift"]["ref_train_steps"])):
        opt.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
        loss = compute_loss_by_name("chunked_ce", h, model.lm_head, batch["labels"], chunk_size=256)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), float(cfg["optimizer"]["grad_clip"]))
        opt.step()
    save_branch_safetensors(model, runs_dir / "drift_F_ref.safetensors")

    # Capture reference layer activations & logits (twice to measure BF16 repeat noise)
    batches = _make_eval_batches(tokenizer, int(cfg["drift"]["eval_seq_len"]), device)
    model.eval()
    ref_layers_1, ref_logits_1, _ = _capture_layers_and_target_logits(model, batches)
    ref_layers_2, ref_logits_2, _ = _capture_layers_and_target_logits(model, batches)
    torch.save({"layers": ref_layers_1, "logits": ref_logits_1}, runs_dir / "drift_ref_act.pt")

    repeat_layer_diff = _compare_layer_tensors(ref_layers_1, ref_layers_2)
    repeat_logit_diff = _logit_kl_and_top1(ref_logits_1, ref_logits_2)
    print("RESULT_JSON=" + json.dumps({
        "record_type": "drift_fixed_weight",
        "timestamp_utc": utc_now_iso(),
        "tag": "gpu0_bf16_repeat_noise",
        "device": 0,
        "precision": "bf16",
        "status": "ok",
        "logits": repeat_logit_diff,
        "layers_summary": {k: v for k, v in repeat_layer_diff.items() if k != "per_layer"},
    }))


def _worker_fixed_weight(cfg: dict[str, Any], runs_dir: Path, tag: str, dev: int, prec: str) -> None:
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{dev}")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, prec, dev, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=seed,
        dtype=torch.bfloat16,
    )
    load_branch_safetensors(model, runs_dir / "drift_F_ref.safetensors", device=device, dtype=torch.bfloat16)

    batches = _make_eval_batches(tokenizer, int(cfg["drift"]["eval_seq_len"]), device)
    cand_layers, cand_logits, _ = _capture_layers_and_target_logits(model, batches)
    ref_obj = torch.load(runs_dir / "drift_ref_act.pt", map_location="cpu", weights_only=True)
    layer_diff = _compare_layer_tensors(ref_obj["layers"], cand_layers)
    logit_diff = _logit_kl_and_top1(ref_obj["logits"], cand_logits)
    print("RESULT_JSON=" + json.dumps({
        "record_type": "drift_fixed_weight",
        "timestamp_utc": utc_now_iso(),
        "tag": tag,
        "device": dev,
        "precision": prec,
        "status": "ok",
        "logits": logit_diff,
        "layers_summary": {k: v for k, v in layer_diff.items() if k != "per_layer"},
    }))


def _worker_train_one_step(
    cfg: dict[str, Any], runs_dir: Path, tag: str, dev: int, prec: str, loss_type: str, opt_type: str
) -> None:
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{dev}")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, prec, dev, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=seed,
        dtype=torch.bfloat16,
    )
    load_branch_safetensors(model, runs_dir / "drift_F0.safetensors", device=device, dtype=torch.bfloat16)

    enable_training_checkpointing(model)
    model.train()
    opt = build_optimizer(get_branch_parameters(model), opt_type=opt_type, lr=float(cfg["optimizer"]["lr"]))
    batch = build_fixed_length_batch(
        tokenizer, 256, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device=device
    )
    opt.zero_grad(set_to_none=True)
    h = forward_hidden_states(model, batch["input_ids"], batch["attention_mask"])
    loss = compute_loss_by_name(loss_type, h, model.lm_head, batch["labels"], chunk_size=int(cfg["seq_bench"]["chunk_size"]))
    loss_val = float(loss.detach().float().item())
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), float(cfg["optimizer"]["grad_clip"])).item())
    opt.step()
    torch.cuda.synchronize(device)

    out_ckpt = runs_dir / f"drift_step1_{tag}.safetensors"
    save_info = save_branch_safetensors(model, out_ckpt)
    print("RESULT_JSON=" + json.dumps({
        "record_type": "drift_train_step1_produce",
        "tag": tag,
        "device": dev,
        "precision": prec,
        "loss_type": loss_type,
        "optimizer": opt_type,
        "status": "ok",
        "train_loss": round(loss_val, 6),
        "grad_norm": round(grad_norm, 6),
        "ckpt_path": str(out_ckpt),
        "ckpt_sha256": save_info["sha256"],
    }))


def _worker_eval_step1_on_primary(cfg: dict[str, Any], runs_dir: Path, tags: list[str]) -> list[dict[str, Any]]:
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, "bf16", 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(
        model,
        cfg["temp_adapter"]["target_modules"],
        int(cfg["temp_adapter"]["rank"]),
        float(cfg["temp_adapter"]["alpha"]),
        seed=seed,
        dtype=torch.bfloat16,
    )
    batches = _make_eval_batches(tokenizer, int(cfg["drift"]["eval_seq_len"]), device)

    load_branch_safetensors(model, runs_dir / "drift_F0.safetensors", device=device, dtype=torch.bfloat16)
    f0_eval = _eval_loss_and_logits(model, batches)

    results_by_tag: dict[str, dict[str, Any]] = {}
    for tag in tags:
        load_branch_safetensors(model, runs_dir / f"drift_step1_{tag}.safetensors", device=device, dtype=torch.bfloat16)
        results_by_tag[tag] = _eval_loss_and_logits(model, batches)

    ref_tag = "gpu0_bf16_adamw"
    ref_eval = results_by_tag[ref_tag]
    out_recs = []
    for tag in tags:
        cur = results_by_tag[tag]
        tgt_kl = _logit_kl_and_top1(ref_eval["target_logits"], cur["target_logits"])
        anc_kl = _logit_kl_and_top1(ref_eval["anchor_logits"], cur["anchor_logits"])
        out_recs.append({
            "record_type": "drift_step1_eval_on_gpu0_bf16",
            "timestamp_utc": utc_now_iso(),
            "tag": tag,
            "ref_tag": ref_tag,
            "status": "ok",
            "f0_target_loss": round(f0_eval["target_loss"], 6),
            "target_loss_after": round(cur["target_loss"], 6),
            "delta_target_loss": round(cur["target_loss"] - f0_eval["target_loss"], 6),
            "f0_anchor_loss": round(f0_eval["anchor_loss"], 6),
            "anchor_loss_after": round(cur["anchor_loss"], 6),
            "delta_anchor_loss": round(cur["anchor_loss"] - f0_eval["anchor_loss"], 6),
            "target_vs_ref": tgt_kl,
            "anchor_vs_ref": anc_kl,
        })
    return out_recs


def _spawn(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {"status": "crash", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1500:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--out", default="results/phase1/04_drift.jsonl")
    parser.add_argument("--mode", default="orchestrate")
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--loss-type", default="chunked_ce")
    parser.add_argument("--opt-type", default="paged_adamw_8bit")
    parser.add_argument("--tags", default="")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "prepare_ref":
        _worker_prepare_ref(cfg, runs_dir)
        return
    if args.mode == "fixed_weight":
        try:
            _worker_fixed_weight(cfg, runs_dir, args.tag, args.device, args.precision)
        except Exception as exc:
            print("RESULT_JSON=" + json.dumps({"record_type": "drift_fixed_weight", "tag": args.tag, "device": args.device, "precision": args.precision, "status": "error", "error": f"{type(exc).__name__}: {exc}"}))
        return
    if args.mode == "train_step1":
        try:
            _worker_train_one_step(cfg, runs_dir, args.tag, args.device, args.precision, args.loss_type, args.opt_type)
        except Exception as exc:
            print("RESULT_JSON=" + json.dumps({"record_type": "drift_train_step1_produce", "tag": args.tag, "device": args.device, "precision": args.precision, "status": "error", "error": f"{type(exc).__name__}: {exc}"}))
        return
    if args.mode == "eval_step1":
        recs = _worker_eval_step1_on_primary(cfg, runs_dir, [x for x in args.tags.split(",") if x])
        print("RESULT_JSON=" + json.dumps({"records": recs}))
        return

    # Orchestrate
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    append_jsonl(out_path, {"record_type": "drift_meta", "timestamp_utc": utc_now_iso(), "git_sha": get_git_sha(), "config_hash": get_config_hash(cfg), "model_revision": cfg["model"]["model_revision"], "eval_seq_len": cfg["drift"]["eval_seq_len"]})

    print("[drift] 1/4 preparing reference F_ref & GPU0 BF16 repeat noise...")
    r_ref = _spawn([sys.executable, __file__, "--mode", "prepare_ref", "--config", args.config])
    append_jsonl(out_path, r_ref)
    print(f"  repeat_noise: kl_mean={r_ref.get('logits', {}).get('kl_mean')} top1={r_ref.get('logits', {}).get('top1_disagree_rate')}")

    print("[drift] 2/4 fixed-weight precision vs device isolation...")
    fw_cases = [
        ("gpu1_bf16", 1, "bf16"),
        ("gpu0_nf4", 0, "nf4"),
        ("gpu1_nf4", 1, "nf4"),
        ("gpu0_int8", 0, "int8"),
        ("gpu1_int8", 1, "int8"),
    ]
    for tag, dev, prec in fw_cases:
        rec = _spawn([sys.executable, __file__, "--mode", "fixed_weight", "--config", args.config, "--tag", tag, "--device", str(dev), "--precision", prec])
        append_jsonl(out_path, rec)
        ls = rec.get("layers_summary", {})
        lg = rec.get("logits", {})
        print(f"  {tag}: status={rec.get('status')} deep_cos_med={ls.get('deep_24_35', {}).get('cos_dist_med')} deep_cos_p95={ls.get('deep_24_35', {}).get('cos_dist_p95')} kl_mean={lg.get('kl_mean')} top1_dis={lg.get('top1_disagree_rate')}")

    print("[drift] 3/4 single-step update from identical F0...")
    train_cases = [
        ("gpu0_bf16_adamw", 0, "bf16", "chunked_ce", "adamw"),
        ("gpu0_bf16_paged8", 0, "bf16", "chunked_ce", "paged_adamw_8bit"),
        ("gpu1_nf4_paged8", 1, "nf4", "chunked_ce", "paged_adamw_8bit"),
        ("gpu1_int8_paged8", 1, "int8", "chunked_ce", "paged_adamw_8bit"),
    ]
    ok_tags = []
    for tag, dev, prec, lt, ot in train_cases:
        rec = _spawn([sys.executable, __file__, "--mode", "train_step1", "--config", args.config, "--tag", tag, "--device", str(dev), "--precision", prec, "--loss-type", lt, "--opt-type", ot])
        append_jsonl(out_path, rec)
        print(f"  train {tag}: status={rec.get('status')} loss={rec.get('train_loss')} grad={rec.get('grad_norm')}")
        if rec.get("status") == "ok":
            ok_tags.append(tag)

    print("[drift] 4/4 evaluating updated F branches back on GPU0 BF16...")
    res = _spawn([sys.executable, __file__, "--mode", "eval_step1", "--config", args.config, "--tags", ",".join(ok_tags)])
    for r in res.get("records", []):
        append_jsonl(out_path, r)
        print(f"  eval {r['tag']}: d_tgt={r['delta_target_loss']} d_anc={r['delta_anchor_loss']} tgt_kl={r['target_vs_ref']['kl_mean']} tgt_top1={r['target_vs_ref']['top1_disagree_rate']} anc_kl={r['anchor_vs_ref']['kl_mean']}")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
