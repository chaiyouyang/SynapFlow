#!/usr/bin/env python3
"""Phase 2 Suite 1: 4-state matrix, update isolation, layer-wise additivity, fresh reload, resume, & failure paths."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from synapflow.checkpoint import (
    CheckpointValidationError,
    load_dual_checkpoint,
    save_dual_checkpoint,
)
from synapflow.dual_adapter import (
    attach_dual_branches,
    check_branch_grads_none,
    compute_dual_base_fingerprint,
    compute_dual_branch_fingerprint,
    compute_dual_branch_norms,
    compute_optimizer_state_fingerprint,
    get_branch_params,
    set_dual_state,
    set_trainable_branch,
    verify_layerwise_additivity,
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
    forward_hidden_states,
    load_frozen_qwen,
    load_tokenizer,
)


def _eval_4_states(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    model.eval()
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, ef, es in (
            ("off", False, False),
            ("F_only", True, False),
            ("S_only", False, True),
            ("F_plus_S", True, True),
        ):
            set_dual_state(model, ef, es)
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            ).logits[:, -12:, :].detach().float().cpu()
            out[name] = logits
    set_dual_state(model, True, True)
    return out


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _worker_main(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    place_cfg = cfg["placements"][args.placement]
    seed = int(cfg["seed"])
    seed_f = int(cfg["seed_f"])
    seed_s = int(cfg["seed_s"])
    lr = float(cfg["optimizer"]["lr"])
    grad_clip = float(cfg["optimizer"]["grad_clip"])
    chunk_size = int(cfg["defaults"]["chunk_size"])
    runs_dir = Path(cfg["paths"]["runs_dir"]) / "dual_verify" / f"{args.tag}"
    runs_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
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
    meta = attach_dual_branches(
        model=model,
        placement_name=args.placement,
        target_modules=list(place_cfg["target_modules"]),
        rank=int(place_cfg["rank"]),
        alpha=float(place_cfg["alpha"]),
        seed_f=seed_f,
        seed_s=seed_s,
        dtype=torch.bfloat16,
    )

    batch_f = build_fixed_length_batch(
        tokenizer, 256, "Project alpha-core updated its test command. What command does it use?", "pnpm test", device=device
    )
    batch_s = build_fixed_length_batch(
        tokenizer, 256, "Project beta-api uses which Python linter?", "ruff check", device=device
    )

    # 1. Zero-init 4-state check
    init_states = _eval_4_states(model, batch_f)
    zero_init_diffs = {
        "F_only_vs_off": _max_abs(init_states["F_only"], init_states["off"]),
        "S_only_vs_off": _max_abs(init_states["S_only"], init_states["off"]),
        "FS_vs_off": _max_abs(init_states["F_plus_S"], init_states["off"]),
    }

    # 2. Update isolation
    enable_training_checkpointing(model)
    model.train()
    opt_type = cfg["optimizer"]["primary_type"] if args.precision == "bf16" and args.device == 0 else cfg["optimizer"]["secondary_type"]
    opt_F = build_optimizer(get_branch_params(model, "F"), opt_type=opt_type, lr=lr)
    opt_S = build_optimizer(get_branch_params(model, "S"), opt_type=opt_type, lr=lr)

    base_fp0 = compute_dual_base_fingerprint(model)
    s_fp0 = compute_dual_branch_fingerprint(model, "S")
    opt_S_fp0 = compute_optimizer_state_fingerprint(opt_S)

    set_dual_state(model, True, True)
    set_trainable_branch(model, "F")
    f_losses, f_grads = [], []
    for _ in range(2):
        opt_F.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch_f["input_ids"], batch_f["attention_mask"])
        loss = compute_loss_by_name("chunked_ce", h, model.lm_head, batch_f["labels"], chunk_size=chunk_size)
        lv = float(loss.detach().float().item())
        loss.backward()
        s_grads_none = check_branch_grads_none(model, "S")
        gn = float(torch.nn.utils.clip_grad_norm_(get_branch_params(model, "F"), grad_clip).item())
        opt_F.step()
        f_losses.append(round(lv, 6))
        f_grads.append(round(gn, 6))
        assert s_grads_none, "Branch S received unexpected gradient while training F!"

    f_isolation = {
        "base_unchanged": compute_dual_base_fingerprint(model) == base_fp0,
        "S_unchanged": compute_dual_branch_fingerprint(model, "S") == s_fp0,
        "S_grad_none": check_branch_grads_none(model, "S"),
        "opt_S_unchanged": compute_optimizer_state_fingerprint(opt_S) == opt_S_fp0,
        "F_norm_B_after": round(compute_dual_branch_norms(model, "F")["norm_B"], 6),
        "losses": f_losses,
        "grad_norms": f_grads,
    }

    f_fp1 = compute_dual_branch_fingerprint(model, "F")
    opt_F_fp1 = compute_optimizer_state_fingerprint(opt_F)

    set_trainable_branch(model, "S")
    s_losses, s_grads = [], []
    for _ in range(2):
        opt_S.zero_grad(set_to_none=True)
        h = forward_hidden_states(model, batch_s["input_ids"], batch_s["attention_mask"])
        loss = compute_loss_by_name("chunked_ce", h, model.lm_head, batch_s["labels"], chunk_size=chunk_size)
        lv = float(loss.detach().float().item())
        loss.backward()
        f_grads_none = check_branch_grads_none(model, "F")
        gn = float(torch.nn.utils.clip_grad_norm_(get_branch_params(model, "S"), grad_clip).item())
        opt_S.step()
        s_losses.append(round(lv, 6))
        s_grads.append(round(gn, 6))
        assert f_grads_none, "Branch F received unexpected gradient while training S!"

    s_isolation = {
        "base_unchanged": compute_dual_base_fingerprint(model) == base_fp0,
        "F_unchanged": compute_dual_branch_fingerprint(model, "F") == f_fp1,
        "F_grad_none": check_branch_grads_none(model, "F"),
        "opt_F_unchanged": compute_optimizer_state_fingerprint(opt_F) == opt_F_fp1,
        "S_norm_B_after": round(compute_dual_branch_norms(model, "S")["norm_B"], 6),
        "losses": s_losses,
        "grad_norms": s_grads,
    }

    # 3. Non-zero 4-state distinctness + layer-wise additive decomposition on exact same input x
    nz_states = _eval_4_states(model, batch_f)
    additivity = verify_layerwise_additivity(model, batch_f["input_ids"], batch_f["attention_mask"])
    nz_diffs = {
        "F_only_vs_off": round(_max_abs(nz_states["F_only"], nz_states["off"]), 6),
        "S_only_vs_off": round(_max_abs(nz_states["S_only"], nz_states["off"]), 6),
        "FS_vs_F_only": round(_max_abs(nz_states["F_plus_S"], nz_states["F_only"]), 6),
        "FS_vs_S_only": round(_max_abs(nz_states["F_plus_S"], nz_states["S_only"]), 6),
    }

    # 4. Save sharded checkpoint v1 + capture uninterrupted 4-state logits
    ckpt_dir = runs_dir / "v1"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    manifest = save_dual_checkpoint(
        model=model,
        ckpt_dir=ckpt_dir,
        model_id=model_id,
        model_revision=revision,
        branch_meta=meta,
        version_id="v1",
        parent_version="v0",
        opt_F=opt_F,
        opt_S=opt_S,
    )
    torch.save(nz_states, runs_dir / "pre_save_4state.pt")

    # 5. Uninterrupted step 3 on F (reference for fresh-process optimizer resume test)
    model.train()
    set_dual_state(model, True, True)
    set_trainable_branch(model, "F")
    opt_F.zero_grad(set_to_none=True)
    h = forward_hidden_states(model, batch_f["input_ids"], batch_f["attention_mask"])
    loss3 = compute_loss_by_name("chunked_ce", h, model.lm_head, batch_f["labels"], chunk_size=chunk_size)
    loss3_val = float(loss3.detach().float().item())
    loss3.backward()
    torch.nn.utils.clip_grad_norm_(get_branch_params(model, "F"), grad_clip)
    opt_F.step()
    f_fp_step3 = compute_dual_branch_fingerprint(model, "F")
    f_norm_step3 = compute_dual_branch_norms(model, "F")
    f_step_val = None
    first_p = get_branch_params(model, "F")[0]
    if first_p in opt_F.state and "step" in opt_F.state[first_p]:
        st = opt_F.state[first_p]["step"]
        f_step_val = float(st.item()) if torch.is_tensor(st) else float(st)

    torch.save(
        {
            "loss3": loss3_val,
            "f_fp_step3": f_fp_step3,
            "f_norm_step3": f_norm_step3,
            "f_step_val": f_step_val,
        },
        runs_dir / "uninterrupted_step3.pt",
    )

    return {
        "record_type": "dual_verify_main",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "config_hash": get_config_hash(cfg),
        "model_revision": revision,
        "seed": seed,
        "tag": args.tag,
        "placement": args.placement,
        "device": args.device,
        "precision": args.precision,
        "optimizer": opt_type,
        "status": "ok",
        "params_F": meta["params_F"],
        "params_S": meta["params_S"],
        "num_wrapped_modules": meta["num_wrapped_modules"],
        "scaling": meta["scaling"],
        "base_module_types": meta["base_module_types"],
        "zero_init_diffs": zero_init_diffs,
        "f_isolation": f_isolation,
        "s_isolation": s_isolation,
        "nonzero_4state_logits_diffs": nz_diffs,
        "layerwise_additivity": additivity,
        "manifest_shards": {k: {"size_bytes": v["size_bytes"], "sha256": v["sha256"][:16]} for k, v in manifest["shards"].items()},
    }


def _worker_reload_and_failures(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    place_cfg = cfg["placements"][args.placement]
    seed = int(cfg["seed"])
    lr = float(cfg["optimizer"]["lr"])
    grad_clip = float(cfg["optimizer"]["grad_clip"])
    chunk_size = int(cfg["defaults"]["chunk_size"])
    runs_dir = Path(cfg["paths"]["runs_dir"]) / "dual_verify" / f"{args.tag}"
    ckpt_dir = runs_dir / "v1"

    set_deterministic_seed(seed)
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
    attach_dual_branches(
        model=model,
        placement_name=args.placement,
        target_modules=list(place_cfg["target_modules"]),
        rank=int(place_cfg["rank"]),
        alpha=float(place_cfg["alpha"]),
        seed_f=9999,  # Deliberately different seed to prove checkpoint truly restores weights
        seed_s=8888,
        dtype=torch.bfloat16,
    )
    opt_type = cfg["optimizer"]["primary_type"] if args.precision == "bf16" and args.device == 0 else cfg["optimizer"]["secondary_type"]
    opt_F = build_optimizer(get_branch_params(model, "F"), opt_type=opt_type, lr=lr)
    opt_S = build_optimizer(get_branch_params(model, "S"), opt_type=opt_type, lr=lr)

    # Fresh-process reload of v1
    load_dual_checkpoint(
        model=model,
        ckpt_dir=ckpt_dir,
        expected_model_id=model_id,
        expected_model_revision=revision,
        expected_placement_name=args.placement,
        opt_F=opt_F,
        opt_S=opt_S,
        require_optim=True,
    )
    batch_f = build_fixed_length_batch(
        tokenizer, 256, "Project alpha-core updated its test command. What command does it use?", "pnpm test", device=device
    )
    pre_save = torch.load(runs_dir / "pre_save_4state.pt", map_location="cpu", weights_only=True)
    reloaded_states = _eval_4_states(model, batch_f)
    reload_4state_diffs = {
        k: _max_abs(reloaded_states[k], pre_save[k]) for k in ("off", "F_only", "S_only", "F_plus_S")
    }

    # Test all 4 failure paths while v1 is live (must reject & leave live weights bit-identical)
    live_f_fp = compute_dual_branch_fingerprint(model, "F")
    live_s_fp = compute_dual_branch_fingerprint(model, "S")
    failure_results: dict[str, dict[str, Any]] = {}

    # (a) Wrong model_revision
    try:
        load_dual_checkpoint(model, ckpt_dir, model_id, "0000000_BAD_REV", args.placement)
        failure_results["bad_revision"] = {"rejected": False}
    except CheckpointValidationError as exc:
        failure_results["bad_revision"] = {
            "rejected": True,
            "reason": str(exc)[:160],
            "state_intact": (compute_dual_branch_fingerprint(model, "F") == live_f_fp and compute_dual_branch_fingerprint(model, "S") == live_s_fp),
        }

    # (b) Wrong placement / rank mismatch
    try:
        load_dual_checkpoint(model, ckpt_dir, model_id, revision, "wrong_placement")
        failure_results["bad_placement"] = {"rejected": False}
    except CheckpointValidationError as exc:
        failure_results["bad_placement"] = {
            "rejected": True,
            "reason": str(exc)[:160],
            "state_intact": (compute_dual_branch_fingerprint(model, "F") == live_f_fp and compute_dual_branch_fingerprint(model, "S") == live_s_fp),
        }

    # (c) Missing S shard
    miss_dir = runs_dir / "tmp_miss"
    if miss_dir.exists():
        shutil.rmtree(miss_dir)
    shutil.copytree(ckpt_dir, miss_dir)
    (miss_dir / "adapters" / "S.safetensors").unlink()
    try:
        load_dual_checkpoint(model, miss_dir, model_id, revision, args.placement)
        failure_results["missing_shard"] = {"rejected": False}
    except CheckpointValidationError as exc:
        failure_results["missing_shard"] = {
            "rejected": True,
            "reason": str(exc)[:160],
            "state_intact": (compute_dual_branch_fingerprint(model, "F") == live_f_fp and compute_dual_branch_fingerprint(model, "S") == live_s_fp),
        }
    shutil.rmtree(miss_dir)

    # (d) Corrupted F shard byte (SHA-256 mismatch)
    bad_dir = runs_dir / "tmp_corrupt"
    if bad_dir.exists():
        shutil.rmtree(bad_dir)
    shutil.copytree(ckpt_dir, bad_dir)
    f_path = bad_dir / "adapters" / "F.safetensors"
    raw = bytearray(f_path.read_bytes())
    raw[-1] ^= 0xFF
    f_path.write_bytes(bytes(raw))
    try:
        load_dual_checkpoint(model, bad_dir, model_id, revision, args.placement)
        failure_results["corrupt_shard"] = {"rejected": False}
    except CheckpointValidationError as exc:
        failure_results["corrupt_shard"] = {
            "rejected": True,
            "reason": str(exc)[:160],
            "state_intact": (compute_dual_branch_fingerprint(model, "F") == live_f_fp and compute_dual_branch_fingerprint(model, "S") == live_s_fp),
        }
    shutil.rmtree(bad_dir)

    # Resume step 3 on F from reloaded v1 + opt_F and compare with uninterrupted run
    enable_training_checkpointing(model)
    model.train()
    set_dual_state(model, True, True)
    set_trainable_branch(model, "F")
    opt_F.zero_grad(set_to_none=True)
    h = forward_hidden_states(model, batch_f["input_ids"], batch_f["attention_mask"])
    loss3 = compute_loss_by_name("chunked_ce", h, model.lm_head, batch_f["labels"], chunk_size=chunk_size)
    loss3_val = float(loss3.detach().float().item())
    loss3.backward()
    torch.nn.utils.clip_grad_norm_(get_branch_params(model, "F"), grad_clip)
    opt_F.step()
    resumed_fp = compute_dual_branch_fingerprint(model, "F")
    resumed_norm = compute_dual_branch_norms(model, "F")
    first_p = get_branch_params(model, "F")[0]
    resumed_step = None
    if first_p in opt_F.state and "step" in opt_F.state[first_p]:
        st = opt_F.state[first_p]["step"]
        resumed_step = float(st.item()) if torch.is_tensor(st) else float(st)

    ref3 = torch.load(runs_dir / "uninterrupted_step3.pt", map_location="cpu", weights_only=True)
    resume_check = {
        "loss3_uninterrupted": round(ref3["loss3"], 6),
        "loss3_resumed": round(loss3_val, 6),
        "loss3_abs_diff": abs(loss3_val - ref3["loss3"]),
        "step_uninterrupted": ref3["f_step_val"],
        "step_resumed": resumed_step,
        "weights_exact_match": resumed_fp == ref3["f_fp_step3"],
        "norm_B_diff": abs(resumed_norm["norm_B"] - ref3["f_norm_step3"]["norm_B"]),
    }

    return {
        "record_type": "dual_verify_reload_and_failures",
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "tag": args.tag,
        "placement": args.placement,
        "device": args.device,
        "precision": args.precision,
        "status": "ok",
        "reload_4state_max_abs_diff": reload_4state_diffs,
        "failure_paths": failure_results,
        "optimizer_resume_step3": resume_check,
    }


def _spawn(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON=")), None)
    if line:
        return json.loads(line.removeprefix("RESULT_JSON="))
    return {"status": "crash", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1500:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--out", default="results/phase2/01_dual_verify.jsonl")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--reload-worker", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--placement", default="o_proj_r128")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", default="bf16")
    args = parser.parse_args()

    if args.worker:
        try:
            rec = _worker_main(args)
        except Exception as exc:
            rec = {"record_type": "dual_verify_main", "tag": args.tag, "placement": args.placement, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    if args.reload_worker:
        try:
            rec = _worker_reload_and_failures(args)
        except Exception as exc:
            rec = {"record_type": "dual_verify_reload_and_failures", "tag": args.tag, "placement": args.placement, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print("RESULT_JSON=" + json.dumps(rec, ensure_ascii=False), flush=True)
        return

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()

    cases = [
        ("bf16_o_proj_r128", "o_proj_r128", 0, "bf16"),
        ("bf16_down_proj_r64", "down_proj_r64", 0, "bf16"),
        ("bf16_all_linear_r16", "all_linear_r16", 0, "bf16"),
        ("int8_o_proj_r128", "o_proj_r128", 1, "int8"),
    ]
    for tag, placement, dev, prec in cases:
        print(f"[dual_verify] {tag} (cuda:{dev}, {prec}, {placement})...")
        r1 = _spawn([sys.executable, __file__, "--worker", "--config", args.config, "--tag", tag, "--placement", placement, "--device", str(dev), "--precision", prec])
        append_jsonl(out_path, r1)
        print(f"  main: status={r1.get('status')} params_F={r1.get('params_F')} add_rel={r1.get('layerwise_additivity', {}).get('max_rel_l2_err')} f_iso={r1.get('f_isolation', {}).get('S_unchanged')} s_iso={r1.get('s_isolation', {}).get('F_unchanged')}")
        if r1.get("status") == "ok":
            r2 = _spawn([sys.executable, __file__, "--reload-worker", "--config", args.config, "--tag", tag, "--placement", placement, "--device", str(dev), "--precision", prec])
            append_jsonl(out_path, r2)
            print(f"  reload: status={r2.get('status')} 4state_diff={r2.get('reload_4state_max_abs_diff')} resume_match={r2.get('optimizer_resume_step3', {}).get('weights_exact_match')} loss3_diff={r2.get('optimizer_resume_step3', {}).get('loss3_abs_diff')}")
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
