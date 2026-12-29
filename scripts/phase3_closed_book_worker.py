#!/usr/bin/env python3
"""Strictly isolated closed-book evaluation subprocess (Group A / Group C ONLY).

By design, this script has ZERO imports of FactLedger, WebUI, dataset answers, or index logic.
It receives only: model coordinates, optional checkpoint directory, and prompt-only questions JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from synapflow.checkpoint import load_dual_checkpoint
from synapflow.dual_adapter import attach_dual_branches, set_dual_state
from synapflow.env import load_yaml, set_deterministic_seed
from synapflow.eval_p3 import generate_closed_book_answer
from synapflow.model_utils import load_frozen_qwen, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--placement", default="o_proj_r128")
    parser.add_argument("--mode", choices=["A", "C"], required=True)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--questions-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_id = cfg["model"]["model_id"]
    revision = cfg["model"]["model_revision"]
    place_cfg = cfg["placements"][args.placement]

    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)

    tokenizer = load_tokenizer(model_id, revision)
    model = load_frozen_qwen(
        model_id=model_id,
        precision="bf16",
        device_index=args.device,
        revision=revision,
        attn_implementation=cfg["model"]["attn_implementation"],
    )

    if args.mode == "C":
        if not args.checkpoint_dir:
            raise ValueError("mode=C requires --checkpoint-dir")
        attach_dual_branches(
            model=model,
            placement_name=args.placement,
            target_modules=list(place_cfg["target_modules"]),
            rank=int(place_cfg["rank"]),
            alpha=float(place_cfg["alpha"]),
            seed_f=int(cfg["seed"]),
            seed_s=int(cfg["seed"]) + 1000,
            dtype=torch.bfloat16,
        )
        load_dual_checkpoint(
            model=model,
            ckpt_dir=args.checkpoint_dir,
            expected_model_id=model_id,
            expected_model_revision=revision,
            expected_placement_name=args.placement,
            opt_F=None,
            opt_S=None,
            require_optim=False,
        )
        set_dual_state(model, True, False)
    else:
        # Mode A: pure frozen base (if checkpoint_dir supplied, still attach & disable F+S to verify switch-back!)
        if args.checkpoint_dir:
            attach_dual_branches(
                model=model,
                placement_name=args.placement,
                target_modules=list(place_cfg["target_modules"]),
                rank=int(place_cfg["rank"]),
                alpha=float(place_cfg["alpha"]),
                seed_f=int(cfg["seed"]),
                seed_s=int(cfg["seed"]) + 1000,
                dtype=torch.bfloat16,
            )
            load_dual_checkpoint(
                model=model,
                ckpt_dir=args.checkpoint_dir,
                expected_model_id=model_id,
                expected_model_revision=revision,
                expected_placement_name=args.placement,
            )
            set_dual_state(model, False, False)

    questions = json.loads(Path(args.questions_json).read_text(encoding="utf-8"))
    preds: dict[str, str] = {}
    for item in questions:
        qid = item["qid"]
        qtext = item["question"]
        # Strictly fresh empty session, zero history, zero retrieval, zero KV reuse
        ans = generate_closed_book_answer(
            model=model,
            tokenizer=tokenizer,
            question=qtext,
            max_new_tokens=args.max_new_tokens,
        )
        preds[qid] = ans

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
