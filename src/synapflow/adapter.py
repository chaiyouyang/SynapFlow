"""Minimal extensible low-rank wrapper (Phase 1 temporary F branch; Phase 2-ready)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


class LowRankBranch(nn.Module):
    """Low-rank delta branch: B(A(x)) * (alpha / rank).

    Initializes A with Kaiming uniform and B with exact zeros so output delta == 0 at init
    while gradients flow immediately on the first backward pass.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank

        self.A = nn.Parameter(torch.empty(self.rank, self.in_features, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cast = x if x.dtype == self.A.dtype else x.to(self.A.dtype)
        # x_cast: [..., in_features], A: [r, in], B: [out, r]
        return torch.nn.functional.linear(
            torch.nn.functional.linear(x_cast, self.A), self.B
        ) * self.scaling


class SynapLinear(nn.Module):
    """Frozen base linear wrapper holding a toggleable temporary F branch.

    Designed so Phase 2 can add an S branch and Phase 5 can register routed side-blocks
    without rewriting base-layer integration. Phase 1 keeps only F active.
    """

    def __init__(
        self,
        base_linear: nn.Module,
        rank: int,
        alpha: float | None = None,
        branch_name: str = "F",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not hasattr(base_linear, "in_features") or not hasattr(base_linear, "out_features"):
            raise TypeError(
                f"Expected linear module with in_features/out_features, got {type(base_linear)}"
            )
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.branch_name = branch_name
        self.enabled = True
        self.branch = LowRankBranch(
            in_features=self.in_features,
            out_features=self.out_features,
            rank=rank,
            alpha=alpha,
            dtype=dtype,
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        delta = self.branch(x)
        if delta.dtype != base_out.dtype:
            delta = delta.to(base_out.dtype)
        return base_out + delta


def _set_submodule(root: nn.Module, qual_name: str, new_module: nn.Module) -> None:
    parts = qual_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def freeze_all_parameters(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def attach_temp_f_branch(
    model: nn.Module,
    target_modules: list[str],
    rank: int,
    alpha: float,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    branch_name: str = "F",
) -> dict[str, Any]:
    """Freeze base model and wrap matching linear projections with SynapLinear."""
    freeze_all_parameters(model)

    targets = set(target_modules)
    matches: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, SynapLinear):
            continue
        leaf = name.split(".")[-1]
        if leaf in targets and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            matches.append((name, mod))

    if not matches:
        raise ValueError(f"No linear modules matched target_modules={target_modules}")

    # Deterministic per-module init identical across devices and base precisions
    rng_state_cpu = torch.random.get_rng_state()
    torch.manual_seed(seed)
    wrapped_shapes: list[dict[str, Any]] = []
    total_branch_params = 0
    try:
        for name, mod in matches:
            device = next(mod.parameters()).device
            wrapper = SynapLinear(
                base_linear=mod,
                rank=rank,
                alpha=alpha,
                branch_name=branch_name,
                dtype=dtype,
            )
            wrapper.branch.to(device=device, dtype=dtype)
            _set_submodule(model, name, wrapper)
            n_params = sum(p.numel() for p in wrapper.branch.parameters())
            total_branch_params += n_params
            wrapped_shapes.append(
                {
                    "name": name,
                    "base_type": type(mod).__name__,
                    "in_features": wrapper.in_features,
                    "out_features": wrapper.out_features,
                    "rank": rank,
                    "params": n_params,
                }
            )
    finally:
        torch.random.set_rng_state(rng_state_cpu)

    # Verify only branch params are trainable
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_params != total_branch_params:
        raise RuntimeError(
            f"Trainable param mismatch: trainable={trainable_params}, branch={total_branch_params}"
        )

    return {
        "branch_name": branch_name,
        "num_wrapped_modules": len(wrapped_shapes),
        "total_branch_params": total_branch_params,
        "branch_dtype": str(dtype),
        "rank": rank,
        "alpha": alpha,
        "sample_shape": wrapped_shapes[0] if wrapped_shapes else None,
        "all_shapes_uniform": len(
            {(s["in_features"], s["out_features"]) for s in wrapped_shapes}
        )
        == 1,
        "base_module_types": sorted({s["base_type"] for s in wrapped_shapes}),
    }


def iter_synap_linears(model: nn.Module) -> list[tuple[str, SynapLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, SynapLinear)]


def set_branch_enabled(model: nn.Module, enabled: bool) -> None:
    for _, m in iter_synap_linears(model):
        m.set_enabled(enabled)


def get_branch_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, m in iter_synap_linears(model):
        params.extend(m.branch.parameters())
    return params


def get_branch_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for name, m in iter_synap_linears(model):
        sd[f"{name}.A"] = m.branch.A.detach().cpu().contiguous()
        sd[f"{name}.B"] = m.branch.B.detach().cpu().contiguous()
    return sd


def save_branch_safetensors(model: nn.Module, path: str | Path) -> dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = get_branch_state_dict(model)
    save_file(sd, str(p))
    file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    total_bytes = p.stat().st_size
    return {
        "path": str(p),
        "sha256": file_sha,
        "size_bytes": total_bytes,
        "num_tensors": len(sd),
    }


def load_branch_safetensors(
    model: nn.Module,
    path: str | Path,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    sd = load_file(str(path), device="cpu")
    modules = dict(iter_synap_linears(model))
    if not modules:
        raise RuntimeError("Model has no SynapLinear modules attached")
    for name, m in modules.items():
        ka = f"{name}.A"
        kb = f"{name}.B"
        if ka not in sd or kb not in sd:
            raise KeyError(f"Missing keys {ka}/{kb} in {path}")
        target_device = device if device is not None else m.branch.A.device
        target_dtype = dtype if dtype is not None else m.branch.A.dtype
        with torch.no_grad():
            m.branch.A.copy_(sd[ka].to(device=target_device, dtype=target_dtype))
            m.branch.B.copy_(sd[kb].to(device=target_device, dtype=target_dtype))


def compute_branch_l2_norm(model: nn.Module) -> dict[str, float]:
    sum_a = 0.0
    sum_b = 0.0
    for _, m in iter_synap_linears(model):
        sum_a += float(m.branch.A.detach().float().pow(2).sum().item())
        sum_b += float(m.branch.B.detach().float().pow(2).sum().item())
    return {"norm_A": math.sqrt(sum_a), "norm_B": math.sqrt(sum_b)}


def compute_base_weight_fingerprint(model: nn.Module) -> str:
    """Fast deterministic SHA-256 over sample base tensors (requires_grad=False) to verify base stays frozen."""
    h = hashlib.sha256()
    checked = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        t = p.detach().contiguous().view(-1)
        if t.numel() == 0:
            continue
        # Hash first 1024 elements as uint8 bytes for speed across all layers
        sample = t[: min(1024, t.numel())].cpu().view(torch.uint8).numpy().tobytes()
        h.update(name.encode("utf-8"))
        h.update(sample)
        checked += 1
    h.update(str(checked).encode("utf-8"))
    return h.hexdigest()
