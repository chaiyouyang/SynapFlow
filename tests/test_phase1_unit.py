"""Phase 1 unit tests: SynapLinear invariants, loss equivalence, and AdamW per-param step verification."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from synapflow.adapter import (
    attach_temp_f_branch,
    compute_base_weight_fingerprint,
    compute_branch_l2_norm,
    get_branch_parameters,
    load_branch_safetensors,
    save_branch_safetensors,
    set_branch_enabled,
)
from synapflow.losses import (
    is_liger_available,
    verify_loss_and_grad_equivalence,
)


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = nn.Linear(64, 32, bias=False)
        self.other = nn.Linear(32, 32, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.o_proj(x))


def test_synap_linear_zero_init_grad_isolation_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _TinyModel().to(dtype=torch.bfloat16)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = model(x)

    meta = attach_temp_f_branch(
        model, target_modules=["o_proj"], rank=8, alpha=8.0, seed=42, dtype=torch.bfloat16
    )
    assert meta["num_wrapped_modules"] == 1
    assert meta["total_branch_params"] == 8 * (64 + 32)
    base_fp_before = compute_base_weight_fingerprint(model)

    # Zero-init equivalence: enabled == disabled == original
    with torch.no_grad():
        out_enabled_init = model(x)
        set_branch_enabled(model, False)
        out_disabled = model(x)
        set_branch_enabled(model, True)
    assert torch.equal(ref_out, out_disabled)
    assert torch.equal(ref_out, out_enabled_init)

    # One step updates ONLY branch params
    opt = torch.optim.AdamW(get_branch_parameters(model), lr=1e-2)
    target = torch.randn_like(ref_out)
    loss = (model(x) - target).float().pow(2).mean()
    loss.backward()
    opt.step()

    assert compute_base_weight_fingerprint(model) == base_fp_before
    norms = compute_branch_l2_norm(model)
    assert norms["norm_B"] > 0.0

    # Save & reload equivalence
    ckpt = tmp_path / "temp_f.safetensors"
    with torch.no_grad():
        out_before_save = model(x)
    save_branch_safetensors(model, ckpt)

    model2 = _TinyModel().to(dtype=torch.bfloat16)
    model2.load_state_dict(
        {
            "o_proj.weight": model.o_proj.base.weight.detach().clone(),
            "other.weight": model.other.weight.detach().clone(),
        }
    )
    attach_temp_f_branch(
        model2, target_modules=["o_proj"], rank=8, alpha=8.0, seed=999, dtype=torch.bfloat16
    )
    load_branch_safetensors(model2, ckpt)
    with torch.no_grad():
        out_after_reload = model2(x)
    assert torch.equal(out_before_save, out_after_reload)


def test_chunked_linear_ce_equivalence_partial_mask() -> None:
    torch.manual_seed(7)
    bs, seq_len, hidden, vocab = 1, 64, 128, 4096
    h = torch.randn(bs, seq_len, hidden, dtype=torch.float32)
    lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.float32)
    labels = torch.full((bs, seq_len), -100, dtype=torch.long)
    labels[:, 40:] = torch.randint(0, vocab, (bs, seq_len - 40))

    res = verify_loss_and_grad_equivalence(h, lm_head, labels, "chunked_ce", chunk_size=7)
    assert res["loss_abs_diff"] < 1e-4, res
    assert res["grad_rel_l2_diff"] < 1e-4, res

    res_full = verify_loss_and_grad_equivalence(
        h, lm_head, labels, "chunked_fullseq_ce", chunk_size=13
    )
    assert res_full["loss_abs_diff"] < 1e-4, res_full
    assert res_full["grad_rel_l2_diff"] < 1e-4, res_full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Liger kernel test")
def test_liger_ce_equivalence_if_installed() -> None:
    avail, info = is_liger_available()
    if not avail:
        pytest.skip(f"liger-kernel unavailable: {info}")
    torch.manual_seed(11)
    h = torch.randn(1, 64, 128, device="cuda:0", dtype=torch.bfloat16)
    lm_head = nn.Linear(128, 8192, bias=False, device="cuda:0", dtype=torch.bfloat16)
    labels = torch.full((1, 64), -100, device="cuda:0", dtype=torch.long)
    labels[:, 32:] = torch.randint(0, 8192, (1, 32), device="cuda:0")
    res = verify_loss_and_grad_equivalence(h, lm_head, labels, "liger_ce")
    assert res["loss_abs_diff"] < 5e-2, res
    assert res["grad_rel_l2_diff"] < 5e-2, res


def test_adamw_per_parameter_step_behavior_empirical() -> None:
    """Empirical check of Codex's SF-0001 correction: PyTorch AdamW tracks step per-parameter."""
    torch.manual_seed(3)
    p1 = nn.Parameter(torch.ones(16, dtype=torch.float32))
    lr = 1e-3
    opt = torch.optim.AdamW([p1], lr=lr, weight_decay=0.0)
    for _ in range(100):
        opt.zero_grad()
        p1.grad = torch.ones_like(p1) * 0.5
        opt.step()

    p2 = nn.Parameter(torch.zeros(16, dtype=torch.float32))
    opt.param_groups[0]["params"].append(p2)
    opt.zero_grad()
    p1.grad = torch.ones_like(p1) * 0.5
    p2.grad = torch.ones_like(p2) * 0.5
    opt.step()

    step_p1 = float(opt.state[p1]["step"].item())
    step_p2 = float(opt.state[p2]["step"].item())
    delta_p2_elem = float(p2.detach()[0].abs().item())
    # Expected step-1 AdamW move for constant nonzero grad with eps=1e-8 is ~lr (1.0x), NOT ~31.6x!
    assert step_p1 == 101.0
    assert step_p2 == 1.0
    assert delta_p2_elem == pytest.approx(lr, rel=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for PagedAdamW8bit test")
def test_paged_adamw8bit_per_parameter_step_empirical() -> None:
    """Empirical check of bitsandbytes PagedAdamW8bit per-parameter step behavior."""
    import bitsandbytes as bnb

    torch.manual_seed(3)
    p1 = nn.Parameter(torch.ones(64, device="cuda:0", dtype=torch.bfloat16))
    lr = 1e-3
    opt = bnb.optim.PagedAdamW8bit([p1], lr=lr, weight_decay=0.0)
    for _ in range(50):
        opt.zero_grad()
        p1.grad = torch.ones_like(p1) * 0.5
        opt.step()

    p2 = nn.Parameter(torch.zeros(64, device="cuda:0", dtype=torch.bfloat16))
    opt.param_groups[0]["params"].append(p2)
    opt.zero_grad()
    p1.grad = torch.ones_like(p1) * 0.5
    p2.grad = torch.ones_like(p2) * 0.5
    opt.step()

    s1 = opt.state[p1].get("step")
    s2 = opt.state[p2].get("step")
    delta_p2_elem = float(p2.detach().float()[0].abs().item())
    assert int(s1) == 51
    assert int(s2) == 1
    assert delta_p2_elem == pytest.approx(lr, rel=5e-2)
