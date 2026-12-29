"""Formal Phase 2 dual-branch (F + S) wrapper, four-state control, and update isolation."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import torch
import torch.nn as nn

from synapflow.adapter import LowRankBranch, _set_submodule, freeze_all_parameters

BranchName = Literal["F", "S"]
TrainTarget = Literal["F", "S", "none"]


class DualSynapLinear(nn.Module):
    """Frozen base linear projection with independently toggleable F (fast) and S (slow) branches.

    y = W x + [enable_F] * B_f(A_f x) * scale + [enable_S] * B_s(A_s x) * scale
    """

    def __init__(
        self,
        base_linear: nn.Module,
        rank: int,
        alpha: float | None = None,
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
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank
        self.branch_dtype = dtype

        self.enable_F = True
        self.enable_S = True
        self.branch_F = LowRankBranch(
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            alpha=self.alpha,
            dtype=dtype,
        )
        self.branch_S = LowRankBranch(
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            alpha=self.alpha,
            dtype=dtype,
        )

    def get_branch(self, name: BranchName) -> LowRankBranch:
        if name == "F":
            return self.branch_F
        if name == "S":
            return self.branch_S
        raise ValueError(f"Unknown branch={name!r}; expected 'F' or 'S'")

    def set_state(self, enable_F: bool, enable_S: bool) -> None:
        self.enable_F = bool(enable_F)
        self.enable_S = bool(enable_S)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enable_F:
            df = self.branch_F(x)
            out = out + (df if df.dtype == out.dtype else df.to(out.dtype))
        if self.enable_S:
            ds = self.branch_S(x)
            out = out + (ds if ds.dtype == out.dtype else ds.to(out.dtype))
        return out


def iter_dual_linears(model: nn.Module) -> list[tuple[str, DualSynapLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, DualSynapLinear)]


def attach_dual_branches(
    model: nn.Module,
    placement_name: str,
    target_modules: list[str],
    rank: int,
    alpha: float,
    seed_f: int = 42,
    seed_s: int = 1042,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Freeze base model and attach formal dual F/S LowRankBranches to target projections."""
    freeze_all_parameters(model)
    targets = set(target_modules)
    matches: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, DualSynapLinear):
            continue
        leaf = name.split(".")[-1]
        if leaf in targets and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            matches.append((name, mod))

    if not matches:
        raise ValueError(f"No linear modules matched target_modules={target_modules}")

    rng_cpu = torch.random.get_rng_state()
    modules_meta: list[dict[str, Any]] = []
    params_f = 0
    params_s = 0
    try:
        # Step 1: instantiate wrappers (will re-init F and S deterministically below)
        wrapped: list[tuple[str, DualSynapLinear]] = []
        for name, mod in matches:
            device = next(mod.parameters()).device
            wrapper = DualSynapLinear(
                base_linear=mod,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
            )
            wrapper.branch_F.to(device=device, dtype=dtype)
            wrapper.branch_S.to(device=device, dtype=dtype)
            _set_submodule(model, name, wrapper)
            wrapped.append((name, wrapper))
            pf = sum(p.numel() for p in wrapper.branch_F.parameters())
            ps = sum(p.numel() for p in wrapper.branch_S.parameters())
            params_f += pf
            params_s += ps
            modules_meta.append(
                {
                    "name": name,
                    "base_type": type(mod).__name__,
                    "in_features": wrapper.in_features,
                    "out_features": wrapper.out_features,
                }
            )

        # Step 2: deterministic independent init for F and S (A Kaiming, B exact zeros)
        torch.manual_seed(seed_f)
        for _, w in wrapped:
            nn.init.kaiming_uniform_(w.branch_F.A, a=math.sqrt(5))
            nn.init.zeros_(w.branch_F.B)

        torch.manual_seed(seed_s)
        for _, w in wrapped:
            nn.init.kaiming_uniform_(w.branch_S.A, a=math.sqrt(5))
            nn.init.zeros_(w.branch_S.B)
    finally:
        torch.random.set_rng_state(rng_cpu)

    # Default to base frozen, neither branch requiring grads until explicitly selected
    set_trainable_branch(model, "none")

    return {
        "placement_name": placement_name,
        "target_modules": list(target_modules),
        "rank": int(rank),
        "alpha": float(alpha),
        "scaling": float(alpha) / int(rank),
        "dtype": str(dtype),
        "seed_f": int(seed_f),
        "seed_s": int(seed_s),
        "num_wrapped_modules": len(modules_meta),
        "params_F": params_f,
        "params_S": params_s,
        "params_total_FS": params_f + params_s,
        "base_module_types": sorted({m["base_type"] for m in modules_meta}),
        "modules": [
            {"name": m["name"], "in_features": m["in_features"], "out_features": m["out_features"]}
            for m in modules_meta
        ],
    }


def set_dual_state(model: nn.Module, enable_F: bool, enable_S: bool) -> None:
    for _, m in iter_dual_linears(model):
        m.set_state(enable_F=enable_F, enable_S=enable_S)


def set_trainable_branch(model: nn.Module, branch: TrainTarget) -> int:
    """Freeze everything except the selected target branch ('F', 'S', or 'none')."""
    freeze_all_parameters(model)
    for _, m in iter_dual_linears(model):
        for p in m.branch_F.parameters():
            p.grad = None
        for p in m.branch_S.parameters():
            p.grad = None
        if branch == "F":
            for p in m.branch_F.parameters():
                p.requires_grad_(True)
        elif branch == "S":
            for p in m.branch_S.parameters():
                p.requires_grad_(True)
        elif branch != "none":
            raise ValueError(f"Unknown trainable branch={branch!r}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if branch in ("F", "S"):
        expected = sum(
            p.numel()
            for _, m in iter_dual_linears(model)
            for p in m.get_branch(branch).parameters()
        )
        if trainable != expected:
            raise RuntimeError(f"Trainable mismatch for {branch}: {trainable} != {expected}")
    elif trainable != 0:
        raise RuntimeError(f"Expected 0 trainable params for 'none', got {trainable}")
    return trainable


def get_branch_params(model: nn.Module, branch: BranchName) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, m in iter_dual_linears(model):
        params.extend(m.get_branch(branch).parameters())
    return params


def get_branch_state_dict(model: nn.Module, branch: BranchName) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for name, m in iter_dual_linears(model):
        b = m.get_branch(branch)
        sd[f"{name}.A"] = b.A.detach().cpu().contiguous()
        sd[f"{name}.B"] = b.B.detach().cpu().contiguous()
    return sd


def compute_dual_base_fingerprint(model: nn.Module) -> str:
    """Deterministic SHA-256 over ALL base (non-branch_F, non-branch_S) parameters regardless of requires_grad."""
    h = hashlib.sha256()
    checked = 0
    for name, p in model.named_parameters():
        if ".branch_F." in name or ".branch_S." in name or name.startswith("branch_F.") or name.startswith("branch_S."):
            continue
        t = p.detach().contiguous().view(-1)
        if t.numel() == 0:
            continue
        sample = t[: min(1024, t.numel())].cpu().view(torch.uint8).numpy().tobytes()
        h.update(name.encode("utf-8"))
        h.update(sample)
        checked += 1
    h.update(str(checked).encode("utf-8"))
    return h.hexdigest()


def compute_dual_branch_fingerprint(model: nn.Module, branch: BranchName) -> str:
    h = hashlib.sha256()
    for name, m in iter_dual_linears(model):
        b = m.get_branch(branch)
        for suffix, t in (("A", b.A), ("B", b.B)):
            raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            h.update(f"{name}.{suffix}".encode("utf-8"))
            h.update(raw)
    return h.hexdigest()


def compute_dual_branch_norms(model: nn.Module, branch: BranchName) -> dict[str, float]:
    sum_a = 0.0
    sum_b = 0.0
    for _, m in iter_dual_linears(model):
        b = m.get_branch(branch)
        sum_a += float(b.A.detach().float().pow(2).sum().item())
        sum_b += float(b.B.detach().float().pow(2).sum().item())
    return {"norm_A": math.sqrt(sum_a), "norm_B": math.sqrt(sum_b)}


def check_branch_grads_none(model: nn.Module, branch: BranchName) -> bool:
    for _, m in iter_dual_linears(model):
        for p in m.get_branch(branch).parameters():
            if p.grad is not None:
                return False
    return True


def compute_optimizer_state_fingerprint(optimizer: torch.optim.Optimizer) -> str:
    """Deterministic SHA-256 over optimizer state dict entries (step counters & buffers)."""
    h = hashlib.sha256()
    sd = optimizer.state_dict()
    state = sd.get("state", {})
    for key in sorted(state.keys(), key=lambda x: str(x)):
        h.update(f"k:{key}".encode("utf-8"))
        entry = state[key]
        for subk in sorted(entry.keys(), key=lambda x: str(x)):
            val = entry[subk]
            h.update(f"s:{subk}".encode("utf-8"))
            if torch.is_tensor(val):
                h.update(str(val.shape).encode("utf-8"))
                h.update(str(val.dtype).encode("utf-8"))
                h.update(val.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            else:
                h.update(repr(val).encode("utf-8"))
    return h.hexdigest()


def verify_layerwise_additivity(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> dict[str, Any]:
    """Capture exact input x entering every DualSynapLinear during one forward pass, then verify
    per-layer additive decomposition: y_FS == y_base + (y_F - y_base) + (y_S - y_base).
    """
    captured_x: dict[str, torch.Tensor] = {}
    hooks = []

    duals = iter_dual_linears(model)
    for name, mod in duals:
        def _pre(m, inp, _name=name):
            # Capture only the first call (whole prefill batch)
            if _name not in captured_x:
                captured_x[_name] = inp[0].detach()
        hooks.append(mod.register_forward_pre_hook(_pre))

    saved_states = {name: (m.enable_F, m.enable_S) for name, m in duals}
    try:
        model.eval()
        with torch.no_grad():
            set_dual_state(model, True, True)
            _ = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    max_abs_err = 0.0
    max_rel_l2 = 0.0
    max_delta_f_norm = 0.0
    max_delta_s_norm = 0.0
    worst_layer = ""

    try:
        with torch.no_grad():
            for name, mod in duals:
                x = captured_x[name]
                mod.set_state(False, False)
                y_base = mod(x).float()
                mod.set_state(True, False)
                y_f = mod(x).float()
                mod.set_state(False, True)
                y_s = mod(x).float()
                mod.set_state(True, True)
                y_fs = mod(x).float()

                df = y_f - y_base
                ds = y_s - y_base
                reconstructed = y_base + df + ds
                diff = y_fs - reconstructed
                abs_err = float(diff.abs().max().item())
                rel_l2 = float(diff.norm().item() / (y_fs.norm().item() + 1e-12))
                df_n = float(df.norm().item())
                ds_n = float(ds.norm().item())
                if rel_l2 >= max_rel_l2:
                    max_rel_l2 = rel_l2
                    worst_layer = name
                max_abs_err = max(max_abs_err, abs_err)
                max_delta_f_norm = max(max_delta_f_norm, df_n)
                max_delta_s_norm = max(max_delta_s_norm, ds_n)
    finally:
        for name, mod in duals:
            ef, es = saved_states[name]
            mod.set_state(ef, es)

    return {
        "num_layers_checked": len(duals),
        "max_abs_err": max_abs_err,
        "max_rel_l2_err": max_rel_l2,
        "worst_layer": worst_layer,
        "max_delta_F_norm": max_delta_f_norm,
        "max_delta_S_norm": max_delta_s_norm,
    }
