"""Frozen Qwen3-4B loading, optimizer construction, and deterministic Non-Thinking batching."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from synapflow.adapter import freeze_all_parameters


def load_tokenizer(model_id: str, revision: str | None = None) -> Any:
    kwargs: dict[str, Any] = {"trust_remote_code": False}
    if revision and revision != "PENDING_DOWNLOAD_LOCK":
        kwargs["revision"] = revision
    tok = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_frozen_qwen(
    model_id: str,
    precision: str,
    device_index: int,
    revision: str | None = None,
    attn_implementation: str = "sdpa",
) -> nn.Module:
    """Load Qwen3-4B onto a single GPU in bf16 / nf4 / int8 with all base params frozen."""
    kwargs: dict[str, Any] = {
        "device_map": {"": f"cuda:{device_index}"},
        "attn_implementation": attn_implementation,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
    }
    if revision and revision != "PENDING_DOWNLOAD_LOCK":
        kwargs["revision"] = revision

    if precision == "bf16":
        kwargs["dtype"] = torch.bfloat16
    elif precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["dtype"] = torch.bfloat16
    elif precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["dtype"] = torch.float16
    else:
        raise ValueError(f"Unsupported precision={precision!r}; expected bf16, nf4, or int8")

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except TypeError:
        # Backward compat with older transformers using torch_dtype instead of dtype
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    model.config.use_cache = True
    freeze_all_parameters(model)
    return model


def enable_training_checkpointing(model: nn.Module) -> None:
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def build_optimizer(
    params: list[nn.Parameter],
    opt_type: str,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    if opt_type == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_type == "paged_adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer type: {opt_type!r}")


def format_non_thinking_pair(tokenizer: Any, prompt_text: str, target_text: str) -> tuple[list[int], list[int]]:
    """Render deterministic Non-Thinking prompt + answer token IDs via Qwen3 chat template."""
    messages_prompt = [{"role": "user", "content": prompt_text}]
    prompt_rendered = tokenizer.apply_chat_template(
        messages_prompt,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_rendered, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text + tokenizer.eos_token, add_special_tokens=False)
    return prompt_ids, target_ids


def build_fixed_length_batch(
    tokenizer: Any,
    seq_len: int,
    prompt_text: str,
    target_text: str,
    device: str | torch.device,
    all_labels_valid: bool = False,
) -> dict[str, torch.Tensor]:
    """Build exact [1, seq_len] batch with deterministic padding/extension for benchmarking.

    When all_labels_valid=False (realistic fact update), only target answer tokens have labels != -100.
    When all_labels_valid=True (worst-case CE stress test), all non-first tokens are valid labels.
    """
    prompt_ids, target_ids = format_non_thinking_pair(tokenizer, prompt_text, target_text)
    filler_text = (
        " Context note: repository configuration audit logs remain isolated per project scope."
    )
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)

    needed_prefix = seq_len - len(target_ids)
    if needed_prefix < len(prompt_ids):
        # Truncate prompt deterministically from the middle while preserving exact total seq_len
        input_ids = prompt_ids[: max(8, needed_prefix)] + target_ids
        input_ids = input_ids[:seq_len]
        prompt_len = max(1, len(input_ids) - len(target_ids))
    else:
        # Repeat filler before target inside user content so attention/compute truly exercises seq_len
        extra = needed_prefix - len(prompt_ids)
        repeated = (filler_ids * ((extra // max(1, len(filler_ids))) + 1))[:extra]
        # Place filler at start of prompt tokens (still valid causal prefix, fixed across precisions)
        input_ids = prompt_ids[:4] + repeated + prompt_ids[4:] + target_ids
        prompt_len = len(input_ids) - len(target_ids)

    assert len(input_ids) == seq_len, f"Expected {seq_len}, got {len(input_ids)}"

    if all_labels_valid:
        labels = list(input_ids)
    else:
        labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, seq_len), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "prompt_len": prompt_len,
        "target_len": len(target_ids),
    }


def forward_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run frozen transformer backbone (model.model) returning final hidden states without calling lm_head."""
    out = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    return out.last_hidden_state
