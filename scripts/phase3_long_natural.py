#!/usr/bin/env python3
"""Phase 3: Non-repetitive natural long-context control (~512, ~1024, ~1850 tokens at start/mid/end)."""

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

from synapflow.env import (
    append_jsonl,
    get_config_hash,
    get_git_sha,
    is_git_dirty,
    load_yaml,
    set_deterministic_seed,
    utc_now_iso,
)
from synapflow.model_utils import format_non_thinking_pair, forward_hidden_states, load_frozen_qwen, load_tokenizer

# 48 completely unique natural technical sentences (NO modulo repetition!)
UNIQUE_SENTENCES = [
    "Distributed storage clusters replicate write-ahead logs across three availability zones before confirming durability to clients.",
    "Kernel schedulers balance cache locality against fairness when migrating compute-bound threads between physical CPU complexes.",
    "Modern compilers run dead-code elimination prior to register allocation so downstream passes optimize smaller control-flow graphs.",
    "Container orchestrators drain running pods gracefully by sending termination signals and awaiting readiness probe deregistration.",
    "Cryptographic key rotation protocols support dual-active signing keys during transition windows to prevent abrupt validation failures.",
    "Relational query planners estimate join cardinality using per-column histograms maintained by periodic vacuum background workers.",
    "Continuous integration runners cache immutable package tarballs keyed by lockfile digests rather than branch names.",
    "Telemetry collectors downsample high-frequency latency histograms while retaining exact tail percentiles for incident response.",
    "Browser rendering engines split layout recalculation from GPU compositing to sustain smooth scrolling across complex documents.",
    "Message brokers enforce consumer group rebalancing protocols so partitioned topics maintain ordered delivery within each key.",
    "Memory allocators segregate small fixed-size objects into slab arenas to curb external fragmentation under bursty workloads.",
    "TLS handshake acceleration leverages session tickets and elliptic-curve ephemeral keys to preserve forward secrecy with low latency.",
    "Static analysis pipelines combine abstract syntax tree checks with taint propagation to uncover unsafe deserialization paths.",
    "Reproducible build systems strip nondeterministic timestamps and normalize archive file ordering inside artifact generators.",
    "Database connection poolers multiplex thousands of short-lived web requests across a bounded set of backend PostgreSQL sessions.",
    "Hardware watchdogs automatically reboot embedded nodes when kernel heartbeats stall beyond configured safety thresholds.",
    "Network load balancers monitor upstream health endpoints and apply exponential backoff before re-admitting flapping instances.",
    "Garbage collectors coordinate concurrent mark phases with write barriers to avoid pausing mutator threads for extended spans.",
    "Vectorized image decoders exploit SIMD instructions to transform macroblocks in parallel directly into planar memory buffers.",
    "File synchronization daemons exchange rolling checksums over TCP streams to transmit only modified byte ranges across sites.",
    "Package registries enforce immutable version publishing so downstream lockfiles remain verifiable years after initial release.",
    "API gateways apply token-bucket rate limiting per tenant key while propagating structured trace context headers downstream.",
    "Embedded flash controllers perform wear leveling by remapping logical block writes across sparsely utilized physical pages.",
    "Time-series databases compress monotonically increasing timestamps with delta-of-delta encoding and floating-point XOR schemes.",
    "Automated canary deployments compare error budgets and p99 latencies between baseline pods and newly promoted release replicas.",
    "Graph coloring heuristics resolve scheduling conflicts inside academic timetabling tools without resorting to exhaustive search.",
    "Zero-copy serialization formats align struct fields along native word boundaries so readers access payloads without parsing overhead.",
    "Audio digital signal processors cascade biquad filters inside fixed-point pipelines to isolate narrow resonance bands.",
    "Version control systems represent repository history as directed acyclic graphs whose nodes carry cryptographic content hashes.",
    "Cloud firewall policies evaluate stateful connection tracking tables before consulting stateless subnet prefix allowlists.",
    "High-precision astronomy pipelines calibrate sensor dark frames and flat-field exposures before stacking sub-minute observations.",
    "Operating system page caches opportunistically prefetch sequential disk extents while evicting cold entries via clock algorithms.",
    "Differential testing harnesses execute identical randomized workloads against two implementations to expose subtle semantic divergence.",
    "Protocol buffers assign stable numeric field tags so older decoders safely skip newly introduced optional attributes.",
    "Thermal management firmware throttles boost frequencies smoothly whenever package sensors approach sustained silicon limits.",
    "Structured logging libraries serialize contextual key-value pairs as UTF-8 JSON lines for deterministic downstream ingestion.",
    "Robotics kinematics solvers iterate damped least-squares updates to avoid singular Jacobian configurations near arm extension.",
    "Formal verification engines translate safety invariants into satisfiability formulas checked exhaustively by SAT solvers.",
    "Content delivery networks terminate HTTP/3 connections near end users while pooling persistent TLS links back to origin servers.",
    "Color management profiles map wide-gamut camera raw captures into standardized display spaces using multidimensional lookup tables.",
    "Speech recognition pipelines extract log-Mel filterbank frames prior to feeding temporal convolution and attention blocks.",
    "Lock-free ring buffers coordinate single-producer single-consumer telemetry queues with atomic acquire-release memory ordering.",
    "Software bill-of-materials generators enumerate transitive open-source dependencies together with SPDX license identifiers.",
    "Geospatial indexing structures organize latitude-longitude points inside Hilbert-curve R-trees for fast bounding-box queries.",
    "Automated backup verifiers periodically restore encrypted snapshots into ephemeral sandboxes and run schema integrity checks.",
    "Power-grid controllers forecast short-term solar generation ramp rates by fusing satellite cloud motion vectors with ground sensors.",
    "Scientific workflow managers checkpoint intermediate array tiles so interrupted simulations resume cleanly from completed stages.",
    "Digital typography engines apply kerning tables and optical hinting instructions to keep glyph stems crisp at small point sizes.",
]

QA_ITEMS = [
    ("aurora-web", "test_command", "pnpm test", "Audit query: provide the active test command belonging to aurora-web."),
    ("aurora-api", "linter", "ruff", "Audit query: provide the active linter belonging to aurora-api."),
    ("boreal-svc", "build_tool", "vite", "Audit query: provide the active build tool belonging to boreal-svc."),
]


def _build_natural_long_item(
    tokenizer: Any,
    target_ctx_tokens: int,
    position: str,
    scope: str,
    fact_key: str,
    value: str,
    question: str,
    device: torch.device,
) -> dict[str, Any]:
    fact_sentence = f"Confirmed configuration note: project {scope} uses {value} as its {fact_key.replace('_', ' ')}."
    # Unique non-repeating filler paragraphs drawn strictly once each (zero duplication!)
    pool = list(UNIQUE_SENTENCES)
    chosen: list[str] = []
    tok_count = 0
    for s in pool:
        slen = len(tokenizer.encode(s, add_special_tokens=False))
        if tok_count + slen > target_ctx_tokens and chosen:
            break
        chosen.append(s)
        tok_count += slen + 1

    if position == "start":
        ordered = [fact_sentence] + chosen
    elif position == "middle":
        mid = len(chosen) // 2
        ordered = chosen[:mid] + [fact_sentence] + chosen[mid:]
    else:
        ordered = chosen + [fact_sentence]

    context_text = " ".join(ordered)
    full_user = f"{context_text}\n\n{question}"
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, full_user, value)
    # Locate exact rendered boundary of the question string at tail of prompt_ids
    rendered_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": full_user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    q_char_start = rendered_prompt.rfind(question)
    q_char_end = q_char_start + len(question)
    enc = tokenizer(rendered_prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    seg_types = []
    for (cs, ce) in offsets:
        if cs < 12:
            seg_types.append("template")
        elif cs >= q_char_end:
            seg_types.append("template_tail")
        elif cs >= q_char_start:
            seg_types.append("question")
        else:
            seg_types.append("context")
    seg_types.extend(["answer"] * len(target_ids))
    input_ids = prompt_ids + target_ids
    if len(seg_types) != len(input_ids):
        seg_types = (seg_types + ["template_tail"] * len(input_ids))[: len(input_ids)]
    labels = [-100] * len(prompt_ids) + target_ids
    return {
        "target_ctx_tokens": target_ctx_tokens,
        "actual_seq_len": len(input_ids),
        "position": position,
        "scope": scope,
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "segment_types": seg_types,
    }


def _worker_capture(cfg: dict[str, Any], runs_dir: Path, precision: str, dev: int) -> None:
    model_id, rev = cfg["model"]["model_id"], cfg["model"]["model_revision"]
    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device(f"cuda:{dev}")
    torch.cuda.set_device(device)
    tok = load_tokenizer(model_id, rev)
    model = load_frozen_qwen(model_id, precision, dev, revision=rev, attn_implementation=cfg["model"]["attn_implementation"])
    model.eval()

    items = []
    for tgt_ctx in (460, 960, 1780):
        for pos in ("start", "middle", "end"):
            for sc, fk, val, q in QA_ITEMS:
                items.append(_build_natural_long_item(tok, tgt_ctx, pos, sc, fk, val, q, device))

    # Stream compare directly against saved BF16 reference to keep RAM small
    captured_logits = []
    captured_losses = []
    captured_layers: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(model.model.layers))}
    hooks = []

    def _mk(i: int):
        def _hk(_m, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured_layers[i].append(hs.detach().float().cpu().squeeze(0))
        return _hk

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(_mk(i)))

    try:
        with torch.no_grad():
            for it in items:
                h = forward_hidden_states(model, it["input_ids"], it["attention_mask"])
                sh = h[:, :-1, :].reshape(-1, h.size(-1))
                sl = it["labels"][:, 1:].reshape(-1)
                mask = sl != -100
                lg = model.lm_head(sh[mask]).detach().float().cpu()
                loss = float(F.cross_entropy(lg, sl[mask].cpu(), reduction="mean").item())
                captured_logits.append(lg)
                captured_losses.append(loss)
    finally:
        for hk in hooks:
            hk.remove()

    # Keep per-item summary to compare cleanly
    meta = [
        {"target_ctx_tokens": it["target_ctx_tokens"], "actual_seq_len": it["actual_seq_len"], "position": it["position"], "scope": it["scope"], "segment_types": it["segment_types"]}
        for it in items
    ]
    if precision == "bf16":
        torch.save({"layers": captured_layers, "logits": captured_logits, "losses": captured_losses, "meta": meta}, runs_dir / "ref_bf16.pt")
        print("RESULT_JSON=" + json.dumps({"status": "ok"}))
        return

    ref = torch.load(runs_dir / "ref_bf16.pt", map_location="cpu", weights_only=True)
    recs = []
    for tgt_ctx in (460, 960, 1780):
        idxs = [i for i, m in enumerate(meta) if m["target_ctx_tokens"] == tgt_ctx]
        all_rl = []
        all_cd = []
        mid_max = 0.0
        deep_max = 0.0
        all_finite = True
        q_rl = []
        a_rl = []
        ctx_rl = []
        seq_lens = [meta[i]["actual_seq_len"] for i in idxs]
        kls = []
        top1_dis = 0
        top1_tot = 0
        sample_kls = []
        for idx in idxs:
            r_lg, c_lg = ref["logits"][idx], captured_logits[idx]
            lp = F.log_softmax(r_lg, dim=-1)
            lq = F.log_softmax(c_lg, dim=-1)
            kl_tok = (lp.exp() * (lp - lq)).sum(dim=-1).numpy()
            kls.extend(kl_tok.tolist())
            sample_kls.append(float(np.mean(kl_tok)))
            dis = (r_lg.argmax(dim=-1) != c_lg.argmax(dim=-1)).numpy()
            top1_dis += int(dis.sum())
            top1_tot += int(len(dis))
            segs = np.array(meta[idx]["segment_types"])
            for li in range(len(captured_layers)):
                rv = ref["layers"][li][idx].float()
                cv = captured_layers[li][idx].float()
                if not (torch.isfinite(rv).all().item() and torch.isfinite(cv).all().item()):
                    all_finite = False
                rl = ((rv - cv).norm(dim=-1) / (rv.norm(dim=-1) + 1e-8)).numpy()
                cd = (1.0 - F.cosine_similarity(rv, cv, dim=-1, eps=1e-8)).numpy()
                all_rl.append(rl)
                all_cd.append(cd)
                if 12 <= li <= 23:
                    mid_max = max(mid_max, float(rl.max()))
                if 24 <= li <= 35:
                    deep_max = max(deep_max, float(rl.max()))
                if (segs == "question").any():
                    q_rl.append(rl[segs == "question"])
                if (segs == "answer").any():
                    a_rl.append(rl[segs == "answer"])
                if (segs == "context").any():
                    ctx_rl.append(rl[segs == "context"])
        rl_flat = np.concatenate(all_rl)
        cd_flat = np.concatenate(all_cd)
        recs.append({
            "record_type": "long_natural_compare",
            "timestamp_utc": utc_now_iso(),
            "git_sha": get_git_sha(),
            "git_dirty": is_git_dirty(),
            "precision": precision,
            "is_manual_reference": precision == "nf4",
            "target_ctx_tokens": tgt_ctx,
            "actual_seq_len_min": min(seq_lens),
            "actual_seq_len_max": max(seq_lens),
            "n_samples": len(idxs),
            "n_pred_tokens": top1_tot,
            "all_finite": all_finite,
            "rel_l2_med": round(float(np.median(rl_flat)), 6),
            "rel_l2_pooled_p95": round(float(np.percentile(rl_flat, 95)), 6),
            "mid_12_23_max": round(mid_max, 6),
            "deep_24_35_max": round(deep_max, 6),
            "question_max_rel_l2": round(float(np.concatenate(q_rl).max()), 6) if q_rl else None,
            "answer_max_rel_l2": round(float(np.concatenate(a_rl).max()), 6) if a_rl else None,
            "context_max_rel_l2": round(float(np.concatenate(ctx_rl).max()), 6) if ctx_rl else None,
            "cos_dist_pooled_p95": round(float(np.percentile(cd_flat, 95)), 6),
            "kl_mean_by_token": round(float(np.mean(kls)), 6),
            "kl_mean_by_sample": round(float(np.mean(sample_kls)), 6),
            "top1_disagree_count": top1_dis,
            "top1_disagree_rate": round(top1_dis / max(1, top1_tot), 4),
            "ref_loss_mean": round(float(np.mean([ref["losses"][i] for i in idxs])), 6),
            "cand_loss_mean": round(float(np.mean([captured_losses[i] for i in idxs])), 6),
        })
    print("RESULT_JSON=" + json.dumps({"status": "ok", "records": recs}, ensure_ascii=False))


def _spawn(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {"status": "crash", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1500:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--out", default="results/phase3/01_long_natural.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    runs_dir = Path(cfg["paths"]["runs_dir"]) / "long_natural"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        _worker_capture(cfg, runs_dir, args.precision, args.device)
        return

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    append_jsonl(out_path, {
        "record_type": "long_natural_meta",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "config_hash": get_config_hash(cfg),
        "model_revision": cfg["model"]["model_revision"],
    })

    print("[long_natural] capturing BF16 ref...")
    r0 = _spawn([sys.executable, __file__, "--worker", "--config", args.config, "--precision", "bf16", "--device", "0"])
    assert r0.get("status") == "ok", r0

    for prec, dev in (("int8", 1), ("nf4", 1)):
        print(f"[long_natural] comparing {prec} vs BF16...")
        rc = _spawn([sys.executable, __file__, "--worker", "--config", args.config, "--precision", prec, "--device", str(dev)])
        assert rc.get("status") == "ok", rc
        for rec in rc["records"]:
            append_jsonl(out_path, rec)
            print(f"  {prec:4s} ctx={rec['actual_seq_len_min']}-{rec['actual_seq_len_max']} (n={rec['n_samples']}, tok={rec['n_pred_tokens']}): mid_max={rec['mid_12_23_max']} deep_max={rec['deep_24_35_max']} pool_p95={rec['rel_l2_pooled_p95']} kl_tok={rec['kl_mean_by_token']} top1={rec['top1_disagree_count']}/{rec['n_pred_tokens']}")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
