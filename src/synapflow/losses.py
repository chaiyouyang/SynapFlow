"""Causal LM loss implementations: standard CE, chunked checkpointed linear CE, and optional Liger CE."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _valid_shift_pair(
    hidden_states: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Standard next-token causal shift
    shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    return shift_hidden, shift_labels


def standard_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
) -> torch.Tensor:
    shift_hidden, shift_labels = _valid_shift_pair(hidden_states, labels)
    logits = lm_head(shift_hidden)
    return F.cross_entropy(logits.float(), shift_labels, ignore_index=-100, reduction="mean")


def chunked_linear_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Memory-bounded exact causal LM cross-entropy using checkpointed token chunks.

    Avoids materializing full [B*T, vocab_size] logits/grads simultaneously.
    Mathematically identical to standard_causal_lm_loss (ignore_index=-100, mean reduction).
    """
    shift_hidden, shift_labels = _valid_shift_pair(hidden_states, labels)
    valid_mask = shift_labels != -100
    valid_count = valid_mask.sum()
    if int(valid_count.item()) == 0:
        return hidden_states.sum() * 0.0

    # Restrict projection exclusively to valid label positions (exact zero grad on masked tokens)
    valid_hidden = shift_hidden[valid_mask]
    valid_labels = shift_labels[valid_mask]
    n_valid = valid_hidden.size(0)

    head_weight = lm_head.weight
    head_bias = getattr(lm_head, "bias", None)

    def _chunk_loss_sum(h_chunk: torch.Tensor, l_chunk: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if h_chunk.dtype != w.dtype:
            h_in = h_chunk.to(w.dtype)
        else:
            h_in = h_chunk
        logits = F.linear(h_in, w, head_bias)
        return F.cross_entropy(logits.float(), l_chunk, reduction="sum")

    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = valid_hidden[start:end]
        l_c = valid_labels[start:end]
        if h_c.requires_grad and torch.is_grad_enabled():
            part = checkpoint(_chunk_loss_sum, h_c, l_c, head_weight, use_reentrant=False)
        else:
            part = _chunk_loss_sum(h_c, l_c, head_weight)
        total_loss = total_loss + part

    return total_loss / valid_count.to(total_loss.dtype)


def chunked_fullseq_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Same chunked checkpointed CE across ALL positions (worst-case stress test when all labels valid)."""
    shift_hidden, shift_labels = _valid_shift_pair(hidden_states, labels)
    valid_count = (shift_labels != -100).sum()
    if int(valid_count.item()) == 0:
        return hidden_states.sum() * 0.0

    head_weight = lm_head.weight
    head_bias = getattr(lm_head, "bias", None)

    def _chunk_loss_sum(h_chunk: torch.Tensor, l_chunk: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h_in = h_chunk if h_chunk.dtype == w.dtype else h_chunk.to(w.dtype)
        logits = F.linear(h_in, w, head_bias)
        return F.cross_entropy(logits.float(), l_chunk, ignore_index=-100, reduction="sum")

    n_tok = shift_hidden.size(0)
    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_c = shift_hidden[start:end]
        l_c = shift_labels[start:end]
        if h_c.requires_grad and torch.is_grad_enabled():
            part = checkpoint(_chunk_loss_sum, h_c, l_c, head_weight, use_reentrant=False)
        else:
            part = _chunk_loss_sum(h_c, l_c, head_weight)
        total_loss = total_loss + part

    return total_loss / valid_count.to(total_loss.dtype)


def is_liger_available() -> tuple[bool, str]:
    import os
    import shutil

    try:
        import importlib.metadata as md
        from liger_kernel.transformers.fused_linear_cross_entropy import (
            LigerFusedLinearCrossEntropyLoss,
        )

        _ = LigerFusedLinearCrossEntropyLoss
        ver = md.version("liger-kernel")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return (
            False,
            f"TritonCCompilerMissing: liger-kernel=={ver} installed, "
            "but no C compiler (CC/gcc/clang) found on host for Triton JIT",
        )
    return True, ver


def liger_linear_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
) -> torch.Tensor:
    from liger_kernel.transformers.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyLoss,
    )

    shift_hidden, shift_labels = _valid_shift_pair(hidden_states, labels)
    w = lm_head.weight
    h_in = shift_hidden if shift_hidden.dtype == w.dtype else shift_hidden.to(w.dtype)
    criterion = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    bias = getattr(lm_head, "bias", None)
    return criterion(w, h_in, shift_labels, bias)


def compute_loss_by_name(
    loss_type: str,
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    if loss_type == "standard_ce":
        return standard_causal_lm_loss(hidden_states, lm_head, labels)
    if loss_type == "chunked_ce":
        return chunked_linear_causal_lm_loss(hidden_states, lm_head, labels, chunk_size=chunk_size)
    if loss_type == "chunked_fullseq_ce":
        return chunked_fullseq_causal_lm_loss(hidden_states, lm_head, labels, chunk_size=chunk_size)
    if loss_type == "liger_ce":
        return liger_linear_causal_lm_loss(hidden_states, lm_head, labels)
    raise ValueError(f"Unknown loss_type={loss_type!r}")


def verify_loss_and_grad_equivalence(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    candidate_loss_type: str,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Compare candidate loss scalar & input gradient against standard_ce under identical inputs."""
    h_ref = hidden_states.detach().clone().requires_grad_(True)
    h_cand = hidden_states.detach().clone().requires_grad_(True)

    loss_ref = standard_causal_lm_loss(h_ref, lm_head, labels)
    loss_ref.backward()
    g_ref = h_ref.grad.detach().float()

    loss_cand = compute_loss_by_name(
        candidate_loss_type, h_cand, lm_head, labels, chunk_size=chunk_size
    )
    loss_cand.backward()
    g_cand = h_cand.grad.detach().float()

    loss_abs_diff = float((loss_ref.detach().float() - loss_cand.detach().float()).abs().item())
    grad_diff_norm = float((g_ref - g_cand).norm().item())
    grad_ref_norm = float(g_ref.norm().item())
    grad_rel_l2 = grad_diff_norm / (grad_ref_norm + 1e-12)
    grad_max_abs = float((g_ref - g_cand).abs().max().item())

    return {
        "candidate_loss_type": candidate_loss_type,
        "loss_ref": float(loss_ref.detach().float().item()),
        "loss_cand": float(loss_cand.detach().float().item()),
        "loss_abs_diff": loss_abs_diff,
        "grad_ref_norm": grad_ref_norm,
        "grad_rel_l2_diff": grad_rel_l2,
        "grad_max_abs_diff": grad_max_abs,
    }
