"""Phase 3 shared BF16 online fast-weight (F) learner supporting 4 update strategies."""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from synapflow.dataset_p3 import (
    DEV_TEMPLATES,
    TRAIN_TEMPLATES,
    expand_deterministic_rewrites,
)
from synapflow.dual_adapter import (
    get_branch_params,
    iter_dual_linears,
    set_dual_state,
    set_trainable_branch,
)
from synapflow.losses import compute_loss_by_name
from synapflow.model_utils import format_non_thinking_pair, forward_hidden_states

STRATEGIES = ("single_step", "repeat_raw", "template_rewrite", "template_plus_anchor")


def _encode_qa_batch(tokenizer: Any, question: str, answer: str, device: torch.device) -> dict[str, Any]:
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, question, answer)
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "total_tokens": len(input_ids),
        "supervised_tokens": len(target_ids),
    }


def snapshot_f_to_cpu(model: torch.nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in iter_dual_linears(model):
        snap[name] = (
            mod.branch_F.A.detach().cpu().clone(),
            mod.branch_F.B.detach().cpu().clone(),
        )
    return snap


def restore_f_from_cpu(
    model: torch.nn.Module, snap: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> None:
    with torch.no_grad():
        for name, mod in iter_dual_linears(model):
            ta, tb = snap[name]
            mod.branch_F.A.copy_(ta.to(device=mod.branch_F.A.device, dtype=mod.branch_F.A.dtype))
            mod.branch_F.B.copy_(tb.to(device=mod.branch_F.B.device, dtype=mod.branch_F.B.dtype))


def compute_layer_f_delta_norms(
    model: torch.nn.Module, before_snap: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> list[dict[str, Any]]:
    """Compute Frobenius norm of ΔW_F (delta A, delta B) aggregated per Transformer layer (0..35)."""
    by_layer: dict[int, float] = {}
    for name, mod in iter_dual_linears(model):
        # Extract layer index from e.g. model.layers.17.self_attn.o_proj
        parts = name.split(".")
        layer_idx = -1
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_idx = int(parts[i + 1])
                break
        a0, b0 = before_snap[name]
        da = (mod.branch_F.A.detach().cpu().float() - a0.float()).pow(2).sum().item()
        db = (mod.branch_F.B.detach().cpu().float() - b0.float()).pow(2).sum().item()
        by_layer[layer_idx] = by_layer.get(layer_idx, 0.0) + da + db
    return [
        {"layer": li, "delta_l2": round(math.sqrt(v), 6)}
        for li, v in sorted(by_layer.items())
    ]


class OnlineFastWeightLearner:
    """Shared BF16 online learning loop updating ONLY F branch on GPU 0."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        optimizer: torch.optim.Optimizer,
        lr: float = 1.5e-4,
        grad_clip: float = 1.0,
        chunk_size: int = 256,
        matched_steps: int = 4,
        rewrite_k: int = 8,
        anchor_k: int = 4,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.lr = lr
        self.grad_clip = grad_clip
        self.chunk_size = chunk_size
        self.matched_steps = matched_steps
        self.rewrite_k = rewrite_k
        self.anchor_k = anchor_k
        self.device = next(model.parameters()).device

    def _build_strategy_schedule(
        self,
        scope: str,
        fact_key: str,
        new_value: str,
        old_value: str | None,
        strategy: str,
        anchor_facts: list[tuple[str, str, str]] | None = None,
    ) -> list[list[tuple[str, str]]]:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy={strategy!r}; expected one of {STRATEGIES}")

        if strategy == "single_step":
            pair = expand_deterministic_rewrites(scope, fact_key, new_value, k=1, old_value=old_value)
            return [pair]

        if strategy == "repeat_raw":
            pair = expand_deterministic_rewrites(scope, fact_key, new_value, k=1, old_value=old_value)
            return [pair for _ in range(self.matched_steps)]

        rewrites = expand_deterministic_rewrites(
            scope, fact_key, new_value, k=self.rewrite_k, old_value=old_value
        )
        # Group into self.matched_steps micro-batches
        per_step = max(1, math.ceil(len(rewrites) / self.matched_steps))
        steps: list[list[tuple[str, str]]] = [
            rewrites[i : i + per_step] for i in range(0, len(rewrites), per_step)
        ]
        while len(steps) < self.matched_steps:
            steps.append([rewrites[len(steps) % len(rewrites)]])
        steps = steps[: self.matched_steps]

        if strategy == "template_plus_anchor" and anchor_facts:
            selected = anchor_facts[: self.anchor_k]
            for idx, (asc, afk, aval) in enumerate(selected):
                q_tpl, a_tpl = TRAIN_TEMPLATES[afk][idx % len(TRAIN_TEMPLATES[afk])]
                steps[idx % len(steps)].append((q_tpl.format(scope=asc), a_tpl.format(value=aval)))
        return steps

    def _dev_gate_check(
        self,
        scope: str,
        fact_key: str,
        new_value: str,
        anchor_facts: list[tuple[str, str, str]] | None,
    ) -> tuple[bool, str]:
        """Lightweight dev-gate using DEV_TEMPLATES (NEVER EVAL_TEMPLATES!)."""
        from synapflow.eval_p3 import generate_closed_book_answer, match_fact_answer

        set_dual_state(self.model, True, False)
        self.model.eval()
        q_tpl, _ = DEV_TEMPLATES[fact_key][0]
        pred = generate_closed_book_answer(
            self.model, self.tokenizer, q_tpl.format(scope=scope), max_new_tokens=20
        )
        if not match_fact_answer(pred, new_value):
            return False, f"开发集改写验证未命中：输出 {pred!r} ≠ 预期 {new_value!r}"

        if anchor_facts:
            asc, afk, aval = anchor_facts[0]
            aq_tpl, _ = DEV_TEMPLATES[afk][1 % len(DEV_TEMPLATES[afk])]
            apred = generate_closed_book_answer(
                self.model, self.tokenizer, aq_tpl.format(scope=asc), max_new_tokens=20
            )
            if not match_fact_answer(apred, aval):
                return False, f"旧事实锚点 {asc} 误改：输出 {apred!r} ≠ 预期 {aval!r}"
        return True, "开发集改写与锚点校验通过"

    def learn_fact(
        self,
        scope: str,
        fact_key: str,
        new_value: str,
        strategy: str = "template_plus_anchor",
        old_value: str | None = None,
        anchor_facts: list[tuple[str, str, str]] | None = None,
        use_dev_gate: bool = False,
        compute_layer_deltas: bool = True,
    ) -> dict[str, Any]:
        """Apply one confirmed fact update to F branch with optional dev-gate & atomic rollback."""
        t0 = time.perf_counter()
        steps_schedule = self._build_strategy_schedule(
            scope=scope,
            fact_key=fact_key,
            new_value=new_value,
            old_value=old_value,
            strategy=strategy,
            anchor_facts=anchor_facts,
        )

        # Copy-on-write snapshot for rollback on rejection/error
        f_snap = snapshot_f_to_cpu(self.model) if (use_dev_gate or compute_layer_deltas) else {}
        opt_snap = None
        if use_dev_gate:
            opt_snap = self.optimizer.state_dict()

        set_dual_state(self.model, True, False)
        set_trainable_branch(self.model, "F")
        self.model.train()

        total_tokens = 0
        supervised_tokens = 0
        losses: list[float] = []
        grad_norms: list[float] = []

        try:
            for micro_batch in steps_schedule:
                self.optimizer.zero_grad(set_to_none=True)
                n_items = len(micro_batch)
                step_loss_val = 0.0
                for q_text, a_text in micro_batch:
                    b = _encode_qa_batch(self.tokenizer, q_text, a_text, self.device)
                    total_tokens += b["total_tokens"]
                    supervised_tokens += b["supervised_tokens"]
                    h = forward_hidden_states(self.model, b["input_ids"], b["attention_mask"])
                    loss = compute_loss_by_name(
                        "chunked_ce", h, self.model.lm_head, b["labels"], chunk_size=self.chunk_size
                    )
                    (loss / n_items).backward()
                    step_loss_val += float(loss.detach().float().item()) / n_items

                gn = float(
                    torch.nn.utils.clip_grad_norm_(
                        get_branch_params(self.model, "F"), self.grad_clip
                    ).item()
                )
                if not (math.isfinite(step_loss_val) and math.isfinite(gn)):
                    raise FloatingPointError(f"Non-finite loss={step_loss_val} or grad_norm={gn}")
                self.optimizer.step()
                losses.append(round(step_loss_val, 6))
                grad_norms.append(round(gn, 6))
        except Exception as exc:
            if f_snap:
                restore_f_from_cpu(self.model, f_snap)
            if opt_snap is not None:
                self.optimizer.load_state_dict(opt_snap)
            set_trainable_branch(self.model, "none")
            self.model.eval()
            return {
                "accepted": False,
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
                "strategy": strategy,
                "optimizer_steps": len(losses),
                "total_tokens": total_tokens,
                "supervised_tokens": supervised_tokens,
                "losses": losses,
                "grad_norms": grad_norms,
                "gpu_seconds": round(time.perf_counter() - t0, 4),
                "layer_deltas": [],
            }

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        gate_ok = True
        gate_reason = "未启用门控（直接写入）"
        if use_dev_gate:
            gate_ok, gate_reason = self._dev_gate_check(scope, fact_key, new_value, anchor_facts)
            if not gate_ok:
                restore_f_from_cpu(self.model, f_snap)
                if opt_snap is not None:
                    self.optimizer.load_state_dict(opt_snap)

        layer_deltas = (
            compute_layer_f_delta_norms(self.model, f_snap)
            if (compute_layer_deltas and f_snap and gate_ok)
            else []
        )
        set_trainable_branch(self.model, "none")
        self.model.eval()

        return {
            "accepted": gate_ok,
            "status": "accepted" if gate_ok else "rejected",
            "reason": gate_reason,
            "strategy": strategy,
            "optimizer_steps": len(steps_schedule),
            "total_tokens": total_tokens,
            "supervised_tokens": supervised_tokens,
            "lr": self.lr,
            "losses": losses,
            "grad_norms": grad_norms,
            "gpu_seconds": round(time.perf_counter() - t0, 4),
            "layer_deltas": layer_deltas,
        }
