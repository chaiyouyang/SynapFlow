#!/usr/bin/env python3
"""Phase 3: 100-fact natural benchmark (Group A, Group B SQLite WAL RAG, Group C 3x4 + multi-seed confirm)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from synapflow.checkpoint import save_dual_checkpoint
from synapflow.dataset_p3 import build_eval_questions, generate_phase3_dataset
from synapflow.dual_adapter import attach_dual_branches, get_branch_params, set_dual_state
from synapflow.env import (
    append_jsonl,
    get_config_hash,
    get_git_sha,
    is_git_dirty,
    load_yaml,
    set_deterministic_seed,
    utc_now_iso,
)
from synapflow.eval_p3 import (
    format_rag_prompt,
    generate_closed_book_answer,
    score_predictions,
)
from synapflow.ledger import FactLedger
from synapflow.model_utils import build_optimizer, enable_training_checkpointing, load_frozen_qwen, load_tokenizer
from synapflow.online_learner import OnlineFastWeightLearner


def _run_closed_book_subprocess(
    cfg_path: str,
    placement: str,
    mode: str,
    ckpt_dir: Path | None,
    questions: list[dict[str, Any]],
    negation_probes: list[dict[str, Any]] | None,
    unknown_probes: list[dict[str, Any]] | None,
    work_dir: Path,
    tag: str,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Invoke strictly isolated phase3_closed_book_worker.py with prompt-only payloads."""
    prompt_only = [{"qid": q["qid"], "question": q["question"]} for q in questions]
    if negation_probes:
        prompt_only.extend({"qid": p["probe_id"], "question": p["question"]} for p in negation_probes)
    if unknown_probes:
        prompt_only.extend({"qid": p["probe_id"], "question": p["question"]} for p in unknown_probes)

    q_path = work_dir / f"{tag}_questions.json"
    o_path = work_dir / f"{tag}_preds.json"
    q_path.write_text(json.dumps(prompt_only, ensure_ascii=False), encoding="utf-8")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "phase3_closed_book_worker.py"),
        "--config", cfg_path,
        "--placement", placement,
        "--mode", mode,
        "--questions-json", str(q_path),
        "--out-json", str(o_path),
        "--device", "0",
        "--max-new-tokens", "20",
    ]
    if ckpt_dir is not None:
        cmd.extend(["--checkpoint-dir", str(ckpt_dir)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"closed_book_worker failed ({tag}): {proc.stderr[-1500:]}")
    raw = json.loads(o_path.read_text(encoding="utf-8"))
    q_preds = {q["qid"]: raw.get(q["qid"], "") for q in questions}
    n_preds = {p["probe_id"]: raw.get(p["probe_id"], "") for p in (negation_probes or [])}
    u_preds = {p["probe_id"]: raw.get(p["probe_id"], "") for p in (unknown_probes or [])}
    return q_preds, n_preds, u_preds


def _run_group_b_rag(cfg: dict[str, Any], ds: dict[str, Any], runs_dir: Path, family: str) -> dict[str, Any]:
    db_path = runs_dir / "group_b_ledger.sqlite"
    if db_path.exists():
        db_path.unlink()
    ledger = FactLedger(db_path)
    for e in ds["events_init"]:
        ledger.record_event(
            event_id=e["event_id"], scope=e["scope"], fact_key=e["fact_key"], op="set",
            new_value=e["new_value"], status="accepted", commit_fact=True,
        )
    for c in ds["events_corrections"]:
        ledger.record_event(
            event_id=c["event_id"], scope=c["scope"], fact_key=c["fact_key"], op="correct",
            old_value=c["old_value"], new_value=c["new_value"], supersedes=c["supersedes"],
            status="accepted", commit_fact=True,
        )

    set_deterministic_seed(int(cfg["seed"]))
    tok = load_tokenizer(cfg["model"]["model_id"], cfg["model"]["model_revision"])
    model = load_frozen_qwen(cfg["model"]["model_id"], "bf16", 0, revision=cfg["model"]["model_revision"], attn_implementation=cfg["model"]["attn_implementation"])
    model.eval()

    active = ledger.get_active_facts()
    seen_all = list(ds["events_init"]) + list(ds["events_corrections"])
    questions = build_eval_questions(seen_all, family=family, include_raw=True)
    q_preds = {}
    for q in questions:
        rp = format_rag_prompt(q["question"], active)
        q_preds[q["qid"]] = generate_closed_book_answer(model, tok, rp, max_new_tokens=20)
    n_preds = {}
    for p in ds["negation_probes"]:
        rp = format_rag_prompt(p["question"], active)
        n_preds[p["probe_id"]] = generate_closed_book_answer(model, tok, rp, max_new_tokens=16)
    u_preds = {}
    for p in ds["unknown_probes"]:
        rp = format_rag_prompt(p["question"], active)
        u_preds[p["probe_id"]] = generate_closed_book_answer(model, tok, rp, max_new_tokens=20)
    ledger.close()

    metrics = score_predictions(
        questions, q_preds,
        earliest_10_fact_ids=set(ds["earliest_10_fact_ids"]),
        negation_probes=ds["negation_probes"], negation_preds=n_preds,
        unknown_probes=ds["unknown_probes"], unknown_preds=u_preds,
    )
    return {
        "record_type": "group_b_rag",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "seed": int(cfg["seed"]),
        "family": family,
        "metrics": metrics,
    }


def _train_group_c_run(
    cfg_path: str,
    placement: str,
    strategy: str,
    seed: int,
    shuffle_order_seed: int,
    eval_family: str,
    runs_dir: Path,
    tag: str,
    include_corrections: bool = True,
) -> dict[str, Any]:
    cfg = load_yaml(cfg_path)
    ds = generate_phase3_dataset(seed=seed, shuffle_order_seed=shuffle_order_seed)
    place_cfg = cfg["placements"][placement]
    work_dir = runs_dir / tag
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tok = load_tokenizer(cfg["model"]["model_id"], cfg["model"]["model_revision"])
    model = load_frozen_qwen(
        cfg["model"]["model_id"], "bf16", 0,
        revision=cfg["model"]["model_revision"],
        attn_implementation=cfg["model"]["attn_implementation"],
    )
    meta = attach_dual_branches(
        model, placement, list(place_cfg["target_modules"]),
        int(place_cfg["rank"]), float(place_cfg["alpha"]),
        seed_f=seed, seed_s=seed + 1000, dtype=torch.bfloat16,
    )
    enable_training_checkpointing(model)
    opt_F = build_optimizer(get_branch_params(model, "F"), "adamw", lr=float(cfg["online"]["lr"]))
    learner = OnlineFastWeightLearner(
        model=model,
        tokenizer=tok,
        optimizer=opt_F,
        lr=float(cfg["online"]["lr"]),
        grad_clip=float(cfg["online"]["grad_clip"]),
        chunk_size=int(cfg["online"]["chunk_size"]),
        matched_steps=int(cfg["online"]["matched_steps"]),
        rewrite_k=int(cfg["online"]["rewrite_k"]),
        anchor_k=int(cfg["online"]["anchor_k"]),
    )

    checkpoints_at = set(cfg["benchmark"]["checkpoints_at"])
    total_tokens = 0
    supervised_tokens = 0
    total_gpu_sec = 0.0
    total_opt_steps = 0
    rejected = 0
    failed = 0
    seen_events: list[dict[str, Any]] = []
    ckpt_paths: dict[int, Path] = {}

    for idx, evt in enumerate(ds["events_init"], start=1):
        anchors = [
            (e["scope"], e["fact_key"], e["new_value"])
            for e in seen_events[-12:]
            if e["scope"] != evt["scope"]
        ][:4]
        res = learner.learn_fact(
            scope=evt["scope"],
            fact_key=evt["fact_key"],
            new_value=evt["new_value"],
            strategy=strategy,
            old_value=None,
            anchor_facts=anchors,
            use_dev_gate=False,
            compute_layer_deltas=False,
        )
        total_tokens += res["total_tokens"]
        supervised_tokens += res["supervised_tokens"]
        total_gpu_sec += res["gpu_seconds"]
        total_opt_steps += res["optimizer_steps"]
        if not res["accepted"]:
            if res["status"] == "rejected":
                rejected += 1
            else:
                failed += 1
        seen_events.append(evt)
        if idx in checkpoints_at:
            cdir = work_dir / f"ckpt_{idx}"
            save_dual_checkpoint(
                model, cdir, cfg["model"]["model_id"], cfg["model"]["model_revision"], meta,
                version_id=f"{tag}_k{idx}", parent_version=None,
            )
            ckpt_paths[idx] = cdir

    # Apply corrections after k=100 if requested
    corr_ckpt = None
    seen_after_corr = list(seen_events)
    if include_corrections:
        for cevt in ds["events_corrections"]:
            anchors = [
                (e["scope"], e["fact_key"], e["new_value"])
                for e in seen_after_corr[-12:]
                if e["scope"] != cevt["scope"]
            ][:4]
            res = learner.learn_fact(
                scope=cevt["scope"],
                fact_key=cevt["fact_key"],
                new_value=cevt["new_value"],
                strategy=strategy,
                old_value=cevt["old_value"],
                anchor_facts=anchors,
                use_dev_gate=False,
                compute_layer_deltas=False,
            )
            total_tokens += res["total_tokens"]
            supervised_tokens += res["supervised_tokens"]
            total_gpu_sec += res["gpu_seconds"]
            total_opt_steps += res["optimizer_steps"]
            if not res["accepted"]:
                rejected += 1
            seen_after_corr.append(cevt)
        corr_ckpt = work_dir / "ckpt_final_corr"
        save_dual_checkpoint(
            model, corr_ckpt, cfg["model"]["model_id"], cfg["model"]["model_revision"], meta,
            version_id=f"{tag}_corr", parent_version=f"{tag}_k100",
        )

    # Free GPU0 before spawning isolated closed-book subprocesses
    del model, opt_F, learner
    torch.cuda.empty_cache()

    eval_curve = {}
    for k in sorted(checkpoints_at):
        # Single paraphrase per seen fact at intermediate checkpoints for clean speed; full 3 paraphrases at k=100
        qs = build_eval_questions(ds["events_init"][:k], family=eval_family, include_raw=(k == 100))
        if k < 100:
            qs = [q for q in qs if q["qid"].endswith("_0")]
        qp, _, _ = _run_closed_book_subprocess(
            cfg_path, placement, "C", ckpt_paths[k], qs, None, None, work_dir, f"k{k}"
        )
        m = score_predictions(qs, qp, earliest_10_fact_ids=set(ds["earliest_10_fact_ids"]))
        eval_curve[str(k)] = m

    final_metrics = None
    switch_back_a_metrics = None
    if corr_ckpt is not None:
        qs_final = build_eval_questions(seen_after_corr, family=eval_family, include_raw=True)
        qp, npd, upd = _run_closed_book_subprocess(
            cfg_path, placement, "C", corr_ckpt, qs_final,
            ds["negation_probes"], ds["unknown_probes"], work_dir, "final_corr"
        )
        final_metrics = score_predictions(
            qs_final, qp,
            earliest_10_fact_ids=set(ds["earliest_10_fact_ids"]),
            negation_probes=ds["negation_probes"], negation_preds=npd,
            unknown_probes=ds["unknown_probes"], unknown_preds=upd,
        )
        # Switch back to A (F+S disabled on same loaded model) to verify clean baseline recovery
        qs_a = [q for q in qs_final if q["qid"].endswith("_0")][:20]
        qpa, _, _ = _run_closed_book_subprocess(
            cfg_path, placement, "A", corr_ckpt, qs_a, None, None, work_dir, "switch_back_a"
        )
        switch_back_a_metrics = score_predictions(qs_a, qpa)

    return {
        "record_type": "group_c_run",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "tag": tag,
        "placement": placement,
        "strategy": strategy,
        "seed": seed,
        "shuffle_order_seed": shuffle_order_seed,
        "eval_family": eval_family,
        "params_F": meta["params_F"],
        "scaling": meta["scaling"],
        "lr": float(cfg["online"]["lr"]),
        "total_opt_steps": total_opt_steps,
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "total_gpu_sec": round(total_gpu_sec, 3),
        "rejected": rejected,
        "failed": failed,
        "num_init_events": len(ds["events_init"]),
        "num_correction_events": len(ds["events_corrections"]) if include_corrections else 0,
        "curve": eval_curve,
        "final_after_corrections": final_metrics,
        "switch_back_a_check": switch_back_a_metrics,
    }


def _spawn_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    raise RuntimeError(f"worker failed: {' '.join(cmd)}\n{proc.stderr[-1500:]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--out", default="results/phase3/02_bench_100.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kind", default="c")
    parser.add_argument("--placement", default="o_proj_r128")
    parser.add_argument("--strategy", default="template_plus_anchor")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--family", default="dev")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        if args.kind == "b":
            ds = generate_phase3_dataset(seed=args.seed, shuffle_order_seed=args.shuffle_seed)
            rec = _run_group_b_rag(cfg, ds, runs_dir, args.family)
        else:
            rec = _train_group_c_run(
                args.config, args.placement, args.strategy, args.seed, args.shuffle_seed, args.family, runs_dir, args.tag
            )
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    append_jsonl(out_path, {
        "record_type": "bench100_meta",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "config_hash": get_config_hash(cfg),
        "model_revision": cfg["model"]["model_revision"],
    })

    # 1. Group A baseline (strictly isolated subprocess, EVAL family)
    ds42 = generate_phase3_dataset(seed=42, shuffle_order_seed=42)
    seen_all = list(ds42["events_init"]) + list(ds42["events_corrections"])
    qs_eval = build_eval_questions(seen_all, family="eval", include_raw=True)
    print("[bench100] Group A frozen base (eval family)...")
    qpa, npa, upa = _run_closed_book_subprocess(
        args.config, "o_proj_r128", "A", None, qs_eval,
        ds42["negation_probes"], ds42["unknown_probes"], runs_dir, "group_a_eval"
    )
    ma = score_predictions(
        qs_eval, qpa, earliest_10_fact_ids=set(ds42["earliest_10_fact_ids"]),
        negation_probes=ds42["negation_probes"], negation_preds=npa,
        unknown_probes=ds42["unknown_probes"], unknown_preds=upa,
    )
    append_jsonl(out_path, {"record_type": "group_a_base", "family": "eval", "metrics": ma})
    print(f"  Group A: para={ma['paraphrase_acc_fact_mean']} raw={ma['raw_acc']} unk_ref={ma['unknown_refusal_rate']}")

    # 2. Group B point-in-time SQLite WAL RAG (EVAL family)
    print("[bench100] Group B SQLite WAL RAG (eval family)...")
    rb = _spawn_json([sys.executable, __file__, "--worker", "--kind", "b", "--config", args.config, "--seed", "42", "--shuffle-seed", "42", "--family", "eval"])
    append_jsonl(out_path, rb)
    mb = rb["metrics"]
    print(f"  Group B: para={mb['paraphrase_acc_fact_mean']} raw={mb['raw_acc']} corr={mb['correction_para_acc']} neg={mb['negation_acc']} unk_ref={mb['unknown_refusal_rate']}")

    # 3. Group C dev matrix: 3 placements x 4 strategies (single seed=42, DEV family)
    dev_runs = []
    for pl in cfg["placements"].keys():
        for st in cfg["online"]["strategies"]:
            tag = f"dev_{pl}_{st}_s42"
            print(f"[bench100] Group C DEV {tag}...")
            rc = _spawn_json([
                sys.executable, __file__, "--worker", "--kind", "c", "--config", args.config,
                "--placement", pl, "--strategy", st, "--seed", "42", "--shuffle-seed", "42",
                "--family", "dev", "--tag", tag,
            ])
            append_jsonl(out_path, rc)
            dev_runs.append(rc)
            fm = rc["final_after_corrections"]
            print(f"  -> para={fm['paraphrase_acc_fact_mean']} raw={fm['raw_acc']} early10={fm['earliest_10_para_acc']} corr={fm['correction_para_acc']} gpu_s={rc['total_gpu_sec']}")

    # Pick best (placement, strategy) on DEV paraphrase_acc_fact_mean (tie-break: lower gpu_sec)
    dev_runs.sort(key=lambda r: (r["final_after_corrections"]["paraphrase_acc_fact_mean"] or 0.0, -r["total_gpu_sec"]), reverse=True)
    winner = dev_runs[0]
    w_pl, w_st = winner["placement"], winner["strategy"]
    print(f"[bench100] DEV winner: {w_pl} + {w_st} (dev para={winner['final_after_corrections']['paraphrase_acc_fact_mean']})")

    # 4. Final frozen EVAL confirmation on winner (paired seeds 42 & 1337 + shuffled order seed 2026) + single_step baseline
    confirm_specs = [
        (w_pl, w_st, 42, 42, f"final_{w_pl}_{w_st}_s42"),
        (w_pl, w_st, 1337, 1337, f"final_{w_pl}_{w_st}_s1337"),
        (w_pl, w_st, 42, int(cfg["shuffle_order_seed"]), f"final_{w_pl}_{w_st}_s42_shuf"),
        (w_pl, "single_step", 42, 42, f"final_{w_pl}_single_step_s42"),
    ]
    for pl, st, sd, sh_sd, tag in confirm_specs:
        print(f"[bench100] Group C FINAL {tag} (eval family)...")
        rc = _spawn_json([
            sys.executable, __file__, "--worker", "--kind", "c", "--config", args.config,
            "--placement", pl, "--strategy", st, "--seed", str(sd), "--shuffle-seed", str(sh_sd),
            "--family", "eval", "--tag", tag,
        ])
        rc["record_type"] = "group_c_final_eval"
        append_jsonl(out_path, rc)
        fm = rc["final_after_corrections"]
        print(f"  -> para={fm['paraphrase_acc_fact_mean']} raw={fm['raw_acc']} sim={fm['similar_pair_para_acc']} early10={fm['earliest_10_para_acc']} corr={fm['correction_para_acc']} neg={fm['negation_acc']} unk_ref={fm['unknown_refusal_rate']} gpu_s={rc['total_gpu_sec']}")

    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
