#!/usr/bin/env python3
"""Phase 2 Suite 4: Disaggregated single-step drift + mid-layer outlier localization + natural unpadded replay."""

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
    is_git_dirty,
    load_yaml,
    set_deterministic_seed,
    utc_now_iso,
)
from synapflow.losses import compute_loss_by_name
from synapflow.model_utils import (
    build_fixed_length_batch,
    build_optimizer,
    enable_training_checkpointing,
    format_non_thinking_pair,
    forward_hidden_states,
    load_frozen_qwen,
    load_tokenizer,
)

# Exact same 8 prompts as Phase 1 so outlier replay matches Phase 1 seq=256 conditions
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

COHERENT_LONG_PARAGRAPHS = [
    "Engineering teams maintaining monorepos separate dependency resolution from build caching so continuous integration stays deterministic across operating systems.",
    "When migrating a JavaScript workspace from npm to pnpm, lockfiles should be regenerated cleanly and peer dependency warnings reviewed before updating pipeline scripts.",
    "Backend services written in Python often adopt ruff for linting and formatting while keeping mypy strictly scoped to typed service interfaces and public DTO schemas.",
    "Frontend applications built with Vite leverage native ES modules during local development and Rollup bundling for production assets with content-hashed filenames.",
    "Operational runbooks emphasize verifying package manager declarations, lockfile presence, and script definitions prior to modifying test commands in unfamiliar repositories.",
    "Database migrations follow expand-and-contract patterns so online workers continue serving reads while schema updates roll out incrementally across replicas.",
    "Benchmark harnesses isolate each configuration in a fresh operating system process to prevent allocator fragmentation and stale cache effects from skewing latency measurements.",
    "Model evaluation protocols strictly separate training templates from held-out phrasing families so generalization claims reflect semantic understanding rather than memorization.",
]


def _build_tagged_filler_batch(tokenizer: Any, seq_len: int, prompt_text: str, target_text: str, device: torch.device) -> dict[str, Any]:
    """Reproduce Phase 1 build_fixed_length_batch exact token layout + per-token segment_type tags."""
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, prompt_text, target_text)
    filler_text = " Context note: repository configuration audit logs remain isolated per project scope."
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    needed_prefix = seq_len - len(target_ids)
    extra = needed_prefix - len(prompt_ids)
    repeated = (filler_ids * ((extra // max(1, len(filler_ids))) + 1))[:extra]
    input_ids = prompt_ids[:4] + repeated + prompt_ids[4:] + target_ids
    prompt_len = len(input_ids) - len(target_ids)
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    seg_types = ["template"] * 4 + ["filler"] * len(repeated) + ["question"] * (len(prompt_ids) - 4) + ["answer"] * len(target_ids)
    assert len(input_ids) == seq_len and len(seg_types) == seq_len
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, seq_len), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "segment_types": seg_types,
    }


def _build_natural_batch(tokenizer: Any, prompt_text: str, target_text: str, device: torch.device) -> dict[str, Any]:
    """Unpadded natural Q&A batch with zero filler and zero padding."""
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, prompt_text, target_text)
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    seg_types = ["template"] * min(4, len(prompt_ids)) + ["question"] * max(0, len(prompt_ids) - 4) + ["answer"] * len(target_ids)
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "segment_types": seg_types,
    }


def _build_coherent_long_batch(tokenizer: Any, approx_ctx_tokens: int, prompt_text: str, target_text: str, device: torch.device) -> dict[str, Any]:
    """Realistic coherent multi-paragraph prefix (no single-sentence filler loop, no padding)."""
    ctx_parts = []
    ctx_ids: list[int] = []
    i = 0
    while len(ctx_ids) < approx_ctx_tokens:
        para = COHERENT_LONG_PARAGRAPHS[i % len(COHERENT_LONG_PARAGRAPHS)]
        ctx_parts.append(f"[Note {i + 1}] {para}")
        ctx_ids = tokenizer.encode(" ".join(ctx_parts), add_special_tokens=False)
        i += 1
    full_prompt = " ".join(ctx_parts) + "\n\nQuestion: " + prompt_text
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, full_prompt, target_text)
    q_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    q_len = min(len(q_ids), max(1, len(prompt_ids) - 4))
    ctx_len = max(0, len(prompt_ids) - 4 - q_len)
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    seg_types = ["template"] * 4 + ["context"] * ctx_len + ["question"] * q_len + ["answer"] * len(target_ids)
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "segment_types": seg_types,
    }


def _capture_suite(model: torch.nn.Module, items: list[dict[str, Any]]) -> dict[str, Any]:
    n_layers = len(model.model.layers)
    layers_out: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers)}
    hooks = []

    def _mk(idx: int):
        def _hk(_m, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            layers_out[idx].append(hs.detach().float().cpu().squeeze(0))
        return _hk

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(_mk(i)))

    target_logits = []
    sample_losses = []
    try:
        model.eval()
        with torch.no_grad():
            for it in items:
                h = forward_hidden_states(model, it["input_ids"], it["attention_mask"])
                shift_h = h[:, :-1, :].reshape(-1, h.size(-1))
                shift_l = it["labels"][:, 1:].reshape(-1)
                mask = shift_l != -100
                lg = model.lm_head(shift_h[mask]).detach().float().cpu()
                loss = float(F.cross_entropy(lg, shift_l[mask].cpu(), reduction="mean").item())
                target_logits.append(lg)
                sample_losses.append(loss)
    finally:
        for hk in hooks:
            hk.remove()

    # Concat per layer across samples
    return {
        "layers": {i: torch.cat(layers_out[i], dim=0) for i in range(n_layers)},
        "target_logits": target_logits,
        "sample_losses": sample_losses,
    }


def _build_flat_meta(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    meta = []
    for it in items:
        for pos, seg in enumerate(it["segment_types"]):
            meta.append({"sample_id": it["sample_id"], "kind": it["kind"], "pos": pos, "segment_type": seg})
    return meta


def _kl_top1(ref_lg: torch.Tensor, cand_lg: torch.Tensor) -> dict[str, Any]:
    lp = F.log_softmax(ref_lg.float(), dim=-1)
    p = lp.exp()
    lq = F.log_softmax(cand_lg.float(), dim=-1)
    kl = (p * (lp - lq)).sum(dim=-1).numpy()
    dis = (ref_lg.argmax(dim=-1) != cand_lg.argmax(dim=-1)).float().numpy()
    return {
        "kl_med": round(float(np.median(kl)), 6),
        "kl_p95": round(float(np.percentile(kl, 95)), 6),
        "kl_max": round(float(np.max(kl)), 6),
        "kl_mean": round(float(np.mean(kl)), 6),
        "top1_disagree_count": int(dis.sum()),
        "top1_disagree_rate": round(float(dis.mean()), 6),
        "num_tokens": int(len(kl)),
    }


def _analyze_outliers(
    ref_layers: dict[int, torch.Tensor],
    cand_layers: dict[int, torch.Tensor],
    flat_meta: list[dict[str, Any]],
    track_top_trace: bool = False,
) -> dict[str, Any]:
    all_rel_l2_chunks = []
    all_cos_chunks = []
    layer_p95_list = []
    top_per_layer: dict[str, list[dict[str, Any]]] = {}
    global_top: list[dict[str, Any]] = []
    seg_rel: dict[str, list[float]] = {}
    seg_cos: dict[str, list[float]] = {}
    seg_min_ref: dict[str, float] = {}
    all_finite = True
    min_ref_norm = float("inf")
    max_abs_diff = 0.0

    for layer_idx in sorted(ref_layers.keys()):
        r = ref_layers[layer_idx].float()
        c = cand_layers[layer_idx].float()
        fin = bool(torch.isfinite(r).all().item() and torch.isfinite(c).all().item())
        all_finite = all_finite and fin

        diff = r - c
        r_norm = r.norm(dim=-1)
        c_norm = c.norm(dim=-1)
        d_norm = diff.norm(dim=-1)
        rel_l2 = d_norm / (r_norm + 1e-8)
        cos_dist = 1.0 - F.cosine_similarity(r, c, dim=-1, eps=1e-8)

        rl_np = rel_l2.numpy()
        cd_np = cos_dist.numpy()
        rn_np = r_norm.numpy()
        cn_np = c_norm.numpy()
        dn_np = d_norm.numpy()

        all_rel_l2_chunks.append(rl_np)
        all_cos_chunks.append(cd_np)
        layer_p95_list.append(float(np.percentile(rl_np, 95)))
        min_ref_norm = min(min_ref_norm, float(rn_np.min()))
        max_abs_diff = max(max_abs_diff, float(dn_np.max()))

        # Top-3 extreme positions in this layer
        top_idxs = np.argsort(rl_np)[-3:][::-1]
        layer_tops = []
        for idx in top_idxs:
            m = flat_meta[int(idx)]
            rec = {
                "layer": layer_idx,
                "flat_idx": int(idx),
                "sample_id": m["sample_id"],
                "pos": m["pos"],
                "segment_type": m["segment_type"],
                "ref_norm": round(float(rn_np[idx]), 6),
                "cand_norm": round(float(cn_np[idx]), 6),
                "abs_diff_norm": round(float(dn_np[idx]), 6),
                "rel_l2": round(float(rl_np[idx]), 6),
                "cos_dist": round(float(cd_np[idx]), 6),
                "is_finite": bool(np.isfinite(rn_np[idx]) and np.isfinite(cn_np[idx])),
            }
            layer_tops.append(rec)
            global_top.append(rec)
        top_per_layer[str(layer_idx)] = layer_tops

    global_top_sorted = sorted(global_top, key=lambda x: x["rel_l2"], reverse=True)[:10]

    # Segment breakdown (across all layers)
    seg_types_arr = np.array([m["segment_type"] for m in flat_meta])
    all_rl_mat = np.stack(all_rel_l2_chunks, axis=0)  # [L, N]
    all_cd_mat = np.stack(all_cos_chunks, axis=0)
    for seg in sorted(set(seg_types_arr.tolist())):
        idx_mask = seg_types_arr == seg
        vals_rl = all_rl_mat[:, idx_mask].ravel()
        vals_cd = all_cd_mat[:, idx_mask].ravel()
        seg_rel[seg] = {
            "count_tokens": int(idx_mask.sum()),
            "med": round(float(np.median(vals_rl)), 6),
            "pooled_p95": round(float(np.percentile(vals_rl, 95)), 6),
            "max": round(float(np.max(vals_rl)), 6),
        }
        seg_cos[seg] = {
            "med": round(float(np.median(vals_cd)), 6),
            "pooled_p95": round(float(np.percentile(vals_cd, 95)), 6),
            "max": round(float(np.max(vals_cd)), 6),
        }
        seg_min_ref[seg] = round(
            float(min(ref_layers[i].float()[idx_mask].norm(dim=-1).min().item() for i in ref_layers)),
            6,
        )

    pooled_rl = all_rl_mat.ravel()
    pooled_cd = all_cd_mat.ravel()

    # Layer-by-layer trace of the #1 worst outlier flat_idx
    worst_trace = []
    if track_top_trace and global_top_sorted:
        wf = global_top_sorted[0]["flat_idx"]
        for layer_idx in sorted(ref_layers.keys()):
            r_v = ref_layers[layer_idx][wf].float()
            c_v = cand_layers[layer_idx][wf].float()
            d_v = r_v - c_v
            rn = float(r_v.norm().item())
            cn = float(c_v.norm().item())
            dn = float(d_v.norm().item())
            rl = dn / (rn + 1e-8)
            cd = float(1.0 - F.cosine_similarity(r_v.unsqueeze(0), c_v.unsqueeze(0), dim=-1, eps=1e-8).item())
            worst_trace.append({
                "layer": layer_idx,
                "ref_norm": round(rn, 6),
                "cand_norm": round(cn, 6),
                "abs_diff_norm": round(dn, 6),
                "rel_l2": round(rl, 6),
                "cos_dist": round(cd, 6),
            })

    return {
        "all_finite": all_finite,
        "min_ref_norm": round(min_ref_norm, 6),
        "max_abs_diff_norm": round(max_abs_diff, 6),
        "rel_l2_med": round(float(np.median(pooled_rl)), 6),
        "rel_l2_pooled_p95": round(float(np.percentile(pooled_rl, 95)), 6),
        "rel_l2_old_p95_of_layer_p95": round(float(np.percentile(layer_p95_list, 95)), 6),
        "rel_l2_max": round(float(np.max(pooled_rl)), 6),
        "cos_dist_med": round(float(np.median(pooled_cd)), 6),
        "cos_dist_pooled_p95": round(float(np.percentile(pooled_cd, 95)), 6),
        "cos_dist_max": round(float(np.max(pooled_cd)), 6),
        "mid_12_23_rel_l2_max": round(float(np.max(all_rl_mat[12:24])), 6),
        "deep_24_35_rel_l2_max": round(float(np.max(all_rl_mat[24:36])), 6),
        "final_35_rel_l2_max": round(float(np.max(all_rl_mat[35])), 6),
        "by_segment_rel_l2": seg_rel,
        "by_segment_cos_dist": seg_cos,
        "by_segment_min_ref_norm": seg_min_ref,
        "global_top10_outliers": global_top_sorted,
        "worst_position_layer_trace": worst_trace,
    }


def _make_suites(tokenizer: Any, device: torch.device, replay_seq: int) -> dict[str, list[dict[str, Any]]]:
    filler_256 = []
    natural = []
    for i, (p, t) in enumerate(TARGET_PROMPTS):
        sid = f"target_{i}"
        filler_256.append({"sample_id": sid, "kind": "trained_target" if i == 0 else "untrained_target", **_build_tagged_filler_batch(tokenizer, replay_seq, p, t, device)})
        natural.append({"sample_id": sid, "kind": "trained_target" if i == 0 else "untrained_target", **_build_natural_batch(tokenizer, p, t, device)})
    for i, (p, t) in enumerate(ANCHOR_PROMPTS):
        sid = f"anchor_{i}"
        filler_256.append({"sample_id": sid, "kind": "anchor", **_build_tagged_filler_batch(tokenizer, replay_seq, p, t, device)})
        natural.append({"sample_id": sid, "kind": "anchor", **_build_natural_batch(tokenizer, p, t, device)})

    long_512 = [
        {"sample_id": "long512_target_0", "kind": "trained_target", **_build_coherent_long_batch(tokenizer, 460, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device)},
        {"sample_id": "long512_anchor_0", "kind": "anchor", **_build_coherent_long_batch(tokenizer, 460, ANCHOR_PROMPTS[0][0], ANCHOR_PROMPTS[0][1], device)},
    ]
    long_1024 = [
        {"sample_id": "long1024_target_0", "kind": "trained_target", **_build_coherent_long_batch(tokenizer, 960, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device)},
        {"sample_id": "long1024_anchor_0", "kind": "anchor", **_build_coherent_long_batch(tokenizer, 960, ANCHOR_PROMPTS[0][0], ANCHOR_PROMPTS[0][1], device)},
    ]
    return {"filler_256": filler_256, "natural_unpadded": natural, "coherent_512": long_512, "coherent_1024": long_1024}


def _worker_prepare_ref(cfg: dict[str, Any], runs_dir: Path) -> None:
    model_id, revision = cfg["model"]["model_id"], cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, "bf16", 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(model, ["o_proj"], 128, 128.0, seed=seed, dtype=torch.bfloat16)
    save_branch_safetensors(model, runs_dir / "F0.safetensors")

    enable_training_checkpointing(model)
    model.train()
    opt = build_optimizer(get_branch_parameters(model), "adamw", lr=float(cfg["optimizer"]["lr"]))
    tb = _build_tagged_filler_batch(tokenizer, 256, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device)
    for _ in range(int(cfg["outlier"]["ref_train_steps"])):
        opt.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, tb["input_ids"], tb["attention_mask"])
        loss = compute_loss_by_name("chunked_ce", h, model.lm_head, tb["labels"], chunk_size=256)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), float(cfg["optimizer"]["grad_clip"]))
        opt.step()
    save_branch_safetensors(model, runs_dir / "F_ref.safetensors")

    suites = _make_suites(tokenizer, device, int(cfg["outlier"]["replay_seq_len"]))
    captured = {k: _capture_suite(model, v) for k, v in suites.items()}
    torch.save(captured, runs_dir / "ref_captures.pt")
    print("RESULT_JSON=" + json.dumps({"status": "ok"}))


def _worker_compare_precision(cfg: dict[str, Any], runs_dir: Path, prec: str, dev: int) -> None:
    model_id, revision = cfg["model"]["model_id"], cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{dev}")
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, prec, dev, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(model, ["o_proj"], 128, 128.0, seed=seed, dtype=torch.bfloat16)
    load_branch_safetensors(model, runs_dir / "F_ref.safetensors", device=device, dtype=torch.bfloat16)

    ref_all = torch.load(runs_dir / "ref_captures.pt", map_location="cpu", weights_only=True)
    suites = _make_suites(tokenizer, device, int(cfg["outlier"]["replay_seq_len"]))
    records = []
    for sname, items in suites.items():
        cand = _capture_suite(model, items)
        ref = ref_all[sname]
        flat_meta = _build_flat_meta(items)
        outlier = _analyze_outliers(ref["layers"], cand["layers"], flat_meta, track_top_trace=(sname == "filler_256"))
        ref_lg = torch.cat(ref["target_logits"], dim=0)
        cand_lg = torch.cat(cand["target_logits"], dim=0)
        kl_all = _kl_top1(ref_lg, cand_lg)
        tgt_idxs = [i for i, it in enumerate(items) if it["kind"] != "anchor"]
        anc_idxs = [i for i, it in enumerate(items) if it["kind"] == "anchor"]
        records.append({
            "record_type": "outlier_suite_compare",
            "timestamp_utc": utc_now_iso(),
            "git_sha": get_git_sha(),
            "git_dirty": is_git_dirty(),
            "suite": sname,
            "device": dev,
            "precision": prec,
            "num_samples": len(items),
            "num_tokens_total": len(flat_meta),
            "ref_target_loss": round(float(np.mean([ref["sample_losses"][i] for i in tgt_idxs])), 6),
            "cand_target_loss": round(float(np.mean([cand["sample_losses"][i] for i in tgt_idxs])), 6),
            "ref_anchor_loss": round(float(np.mean([ref["sample_losses"][i] for i in anc_idxs])), 6),
            "cand_anchor_loss": round(float(np.mean([cand["sample_losses"][i] for i in anc_idxs])), 6),
            "logits_all_targets_and_anchors": kl_all,
            "outlier_analysis": outlier,
        })
    print("RESULT_JSON=" + json.dumps({"status": "ok", "records": records}, ensure_ascii=False))


def _worker_train_step1(cfg: dict[str, Any], runs_dir: Path, tag: str, dev: int, prec: str, opt_type: str) -> None:
    model_id, revision = cfg["model"]["model_id"], cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device(f"cuda:{dev}")
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, prec, dev, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(model, ["o_proj"], 128, 128.0, seed=seed, dtype=torch.bfloat16)
    load_branch_safetensors(model, runs_dir / "F0.safetensors", device=device, dtype=torch.bfloat16)

    enable_training_checkpointing(model)
    model.train()
    opt = build_optimizer(get_branch_parameters(model), opt_type=opt_type, lr=float(cfg["optimizer"]["lr"]))
    tb = _build_tagged_filler_batch(tokenizer, 256, TARGET_PROMPTS[0][0], TARGET_PROMPTS[0][1], device)
    opt.zero_grad(set_to_none=True)
    h = forward_hidden_states(model, tb["input_ids"], tb["attention_mask"])
    loss = compute_loss_by_name("chunked_ce", h, model.lm_head, tb["labels"], chunk_size=256)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(get_branch_parameters(model), float(cfg["optimizer"]["grad_clip"]))
    opt.step()
    torch.cuda.synchronize(device)
    save_branch_safetensors(model, runs_dir / f"step1_{tag}.safetensors")
    print("RESULT_JSON=" + json.dumps({"status": "ok", "tag": tag}))


def _worker_eval_disaggregated_drift(cfg: dict[str, Any], runs_dir: Path, tags: list[str]) -> None:
    model_id, revision = cfg["model"]["model_id"], cfg["model"]["model_revision"]
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(model_id, "bf16", 0, revision=revision, attn_implementation=cfg["model"]["attn_implementation"])
    attach_temp_f_branch(model, ["o_proj"], 128, 128.0, seed=seed, dtype=torch.bfloat16)
    items = _make_suites(tokenizer, device, int(cfg["outlier"]["replay_seq_len"]))["filler_256"]

    def _eval_tag(path: Path) -> dict[str, Any]:
        load_branch_safetensors(model, path, device=device, dtype=torch.bfloat16)
        cap = _capture_suite(model, items)
        by_bucket: dict[str, dict[str, Any]] = {}
        for bucket in ("trained_target", "untrained_target", "anchor"):
            idxs = [i for i, it in enumerate(items) if it["kind"] == bucket]
            by_bucket[bucket] = {
                "logits": torch.cat([cap["target_logits"][i] for i in idxs], dim=0),
                "loss": float(np.mean([cap["sample_losses"][i] for i in idxs])),
            }
        return by_bucket

    f0 = _eval_tag(runs_dir / "F0.safetensors")
    evals = {t: _eval_tag(runs_dir / f"step1_{t}.safetensors") for t in tags}

    recs = []
    for ref_tag in ("gpu0_bf16_adamw", "gpu0_bf16_paged8"):
        ref_b = evals[ref_tag]
        for t in tags:
            cur_b = evals[t]
            rec = {
                "record_type": "disaggregated_step1_drift",
                "timestamp_utc": utc_now_iso(),
                "git_sha": get_git_sha(),
                "git_dirty": is_git_dirty(),
                "ref_tag": ref_tag,
                "cand_tag": t,
                "buckets": {},
            }
            for bucket in ("trained_target", "untrained_target", "anchor"):
                rec["buckets"][bucket] = {
                    "f0_loss": round(f0[bucket]["loss"], 6),
                    "loss_after": round(cur_b[bucket]["loss"], 6),
                    "delta_loss": round(cur_b[bucket]["loss"] - f0[bucket]["loss"], 6),
                    **_kl_top1(ref_b[bucket]["logits"], cur_b[bucket]["logits"]),
                }
            recs.append(rec)
    print("RESULT_JSON=" + json.dumps({"status": "ok", "records": recs}, ensure_ascii=False))


def _spawn(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {"status": "crash", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1500:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--out", default="results/phase2/04_outlier_and_drift.jsonl")
    parser.add_argument("--mode", default="orchestrate")
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--tag", default="")
    parser.add_argument("--opt-type", default="paged_adamw_8bit")
    parser.add_argument("--tags", default="")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    runs_dir = Path(cfg["paths"]["runs_dir"]) / "outlier"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "prepare_ref":
        _worker_prepare_ref(cfg, runs_dir)
        return
    if args.mode == "compare":
        _worker_compare_precision(cfg, runs_dir, args.precision, args.device)
        return
    if args.mode == "train_step1":
        _worker_train_step1(cfg, runs_dir, args.tag, args.device, args.precision, args.opt_type)
        return
    if args.mode == "eval_drift":
        _worker_eval_disaggregated_drift(cfg, runs_dir, [x for x in args.tags.split(",") if x])
        return

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    append_jsonl(out_path, {
        "record_type": "outlier_drift_meta",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "config_hash": get_config_hash(cfg),
        "model_revision": cfg["model"]["model_revision"],
    })

    print("[outlier] 1/4 preparing BF16 F_ref & multi-suite captures...")
    r0 = _spawn([sys.executable, __file__, "--mode", "prepare_ref", "--config", args.config])
    assert r0.get("status") == "ok", r0

    print("[outlier] 2/4 running INT8 & NF4 outlier localization across 4 suites...")
    for prec, dev in (("int8", 1), ("nf4", 1)):
        rc = _spawn([sys.executable, __file__, "--mode", "compare", "--config", args.config, "--precision", prec, "--device", str(dev)])
        assert rc.get("status") == "ok", rc
        for rec in rc["records"]:
            append_jsonl(out_path, rec)
            oa = rec["outlier_analysis"]
            kl = rec["logits_all_targets_and_anchors"]
            print(f"  [{prec:4s} | {rec['suite']:16s}] finite={oa['all_finite']} mid_max={oa['mid_12_23_rel_l2_max']} deep_max={oa['deep_24_35_rel_l2_max']} pool_p95={oa['rel_l2_pooled_p95']} old_p95={oa['rel_l2_old_p95_of_layer_p95']} kl_mean={kl['kl_mean']} top1={kl['top1_disagree_rate']}")

    print("[outlier] 3/4 training step-1 branches for disaggregated drift...")
    tcases = [
        ("gpu0_bf16_adamw", 0, "bf16", "adamw"),
        ("gpu0_bf16_paged8", 0, "bf16", "paged_adamw_8bit"),
        ("gpu1_int8_paged8", 1, "int8", "paged_adamw_8bit"),
        ("gpu1_nf4_paged8", 1, "nf4", "paged_adamw_8bit"),
    ]
    for tag, dev, prec, ot in tcases:
        rt = _spawn([sys.executable, __file__, "--mode", "train_step1", "--config", args.config, "--tag", tag, "--device", str(dev), "--precision", prec, "--opt-type", ot])
        assert rt.get("status") == "ok", rt

    print("[outlier] 4/4 evaluating disaggregated step-1 drift vs both AdamW & PagedAdamW8bit...")
    re = _spawn([sys.executable, __file__, "--mode", "eval_drift", "--config", args.config, "--tags", ",".join(t[0] for t in tcases)])
    assert re.get("status") == "ok", re
    for rec in re["records"]:
        append_jsonl(out_path, rec)
        bt = rec["buckets"]
        print(f"  ref={rec['ref_tag']:16s} cand={rec['cand_tag']:16s} | trn_kl={bt['trained_target']['kl_mean']} untrn_kl={bt['untrained_target']['kl_mean']} anc_kl={bt['anchor']['kl_mean']}")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
