"""Phase 2 unit tests: DualSynapLinear 4-state, isolation, additivity, checkpoints & failure paths."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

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
    iter_dual_linears,
    set_dual_state,
    set_trainable_branch,
)


class _TinyDualModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = nn.Linear(64, 32, bias=False)
        self.down_proj = nn.Linear(32, 32, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.o_proj(x)))


def _make_model(seed: int = 0) -> _TinyDualModel:
    torch.manual_seed(seed)
    return _TinyDualModel().to(dtype=torch.bfloat16)


def test_dual_four_state_zero_init_and_isolation() -> None:
    model = _make_model(0)
    x = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    target = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        y_orig = model(x)

    meta = attach_dual_branches(
        model,
        placement_name="o_proj_r8",
        target_modules=["o_proj"],
        rank=8,
        alpha=8.0,
        seed_f=42,
        seed_s=1042,
        dtype=torch.bfloat16,
    )
    assert meta["num_wrapped_modules"] == 1
    assert meta["params_F"] == 8 * (64 + 32)
    assert meta["params_S"] == 8 * (64 + 32)

    # Four-state zero-init equivalence
    with torch.no_grad():
        for ef, es in ((False, False), (True, False), (False, True), (True, True)):
            set_dual_state(model, ef, es)
            assert torch.equal(model(x), y_orig)

    base_fp0 = compute_dual_base_fingerprint(model)
    s_fp0 = compute_dual_branch_fingerprint(model, "S")
    opt_F = torch.optim.AdamW(get_branch_params(model, "F"), lr=1e-2)
    opt_S = torch.optim.AdamW(get_branch_params(model, "S"), lr=1e-2)
    opt_S_fp0 = compute_optimizer_state_fingerprint(opt_S)

    # Train F only
    set_dual_state(model, True, True)
    set_trainable_branch(model, "F")
    opt_F.zero_grad(set_to_none=True)
    loss_f = (model(x) - target).float().pow(2).mean()
    loss_f.backward()
    assert check_branch_grads_none(model, "S")
    opt_F.step()

    assert compute_dual_base_fingerprint(model) == base_fp0
    assert compute_dual_branch_fingerprint(model, "S") == s_fp0
    assert compute_optimizer_state_fingerprint(opt_S) == opt_S_fp0
    assert compute_dual_branch_norms(model, "F")["norm_B"] > 0.0

    # Train S only
    f_fp1 = compute_dual_branch_fingerprint(model, "F")
    opt_F_fp1 = compute_optimizer_state_fingerprint(opt_F)
    set_trainable_branch(model, "S")
    opt_S.zero_grad(set_to_none=True)
    loss_s = (model(x) - target * 0.5).float().pow(2).mean()
    loss_s.backward()
    assert check_branch_grads_none(model, "F")
    opt_S.step()

    assert compute_dual_base_fingerprint(model) == base_fp0
    assert compute_dual_branch_fingerprint(model, "F") == f_fp1
    assert compute_optimizer_state_fingerprint(opt_F) == opt_F_fp1
    assert compute_dual_branch_norms(model, "S")["norm_B"] > 0.0

    # Verify per-layer additive formula on exact same layer input x
    _, dual = iter_dual_linears(model)[0]
    with torch.no_grad():
        dual.set_state(False, False)
        yb = dual(x).float()
        dual.set_state(True, False)
        yf = dual(x).float()
        dual.set_state(False, True)
        ys = dual(x).float()
        dual.set_state(True, True)
        yfs = dual(x).float()
    diff = (yfs - (yb + (yf - yb) + (ys - yb))).norm().item()
    rel = diff / (yfs.norm().item() + 1e-12)
    assert rel < 1e-2


def test_sharded_checkpoint_resume_and_failure_paths(tmp_path: Path) -> None:
    model = _make_model(1)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    target = torch.randn(2, 4, 32, dtype=torch.bfloat16)

    meta = attach_dual_branches(model, "o_proj_r8", ["o_proj"], 8, 8.0, 42, 1042, torch.bfloat16)
    opt_F = torch.optim.AdamW(get_branch_params(model, "F"), lr=5e-3)
    opt_S = torch.optim.AdamW(get_branch_params(model, "S"), lr=5e-3)

    # 2 steps on F, 1 step on S
    for _ in range(2):
        set_trainable_branch(model, "F")
        opt_F.zero_grad(set_to_none=True)
        (model(x) - target).float().pow(2).mean().backward()
        opt_F.step()
    set_trainable_branch(model, "S")
    opt_S.zero_grad(set_to_none=True)
    (model(x) - target).float().pow(2).mean().backward()
    opt_S.step()

    ckpt_dir = tmp_path / "v1"
    save_dual_checkpoint(
        model, ckpt_dir, "tiny", "rev1", meta, version_id="v1", opt_F=opt_F, opt_S=opt_S
    )

    # Capture uninterrupted 4-state outputs and take 1 more F step for resume parity check
    states_saved = {}
    with torch.no_grad():
        for name, ef, es in (("off", False, False), ("F", True, False), ("S", False, True), ("FS", True, True)):
            set_dual_state(model, ef, es)
            states_saved[name] = model(x).clone()

    set_dual_state(model, True, True)
    set_trainable_branch(model, "F")
    opt_F.zero_grad(set_to_none=True)
    (model(x) - target).float().pow(2).mean().backward()
    opt_F.step()
    fp_f_after_step3 = compute_dual_branch_fingerprint(model, "F")

    # Reload in fresh model + optimizers and verify 4-state match + resume step parity
    model2 = _TinyDualModel().to(dtype=torch.bfloat16)
    model2.load_state_dict(base_state)
    attach_dual_branches(model2, "o_proj_r8", ["o_proj"], 8, 8.0, 999, 1999, torch.bfloat16)
    opt_F2 = torch.optim.AdamW(get_branch_params(model2, "F"), lr=5e-3)
    opt_S2 = torch.optim.AdamW(get_branch_params(model2, "S"), lr=5e-3)
    load_dual_checkpoint(model2, ckpt_dir, "tiny", "rev1", "o_proj_r8", opt_F=opt_F2, opt_S=opt_S2)

    with torch.no_grad():
        for name, ef, es in (("off", False, False), ("F", True, False), ("S", False, True), ("FS", True, True)):
            set_dual_state(model2, ef, es)
            assert torch.equal(model2(x), states_saved[name])

    set_dual_state(model2, True, True)
    set_trainable_branch(model2, "F")
    opt_F2.zero_grad(set_to_none=True)
    (model2(x) - target).float().pow(2).mean().backward()
    opt_F2.step()
    assert compute_dual_branch_fingerprint(model2, "F") == fp_f_after_step3

    # Failure paths must raise CheckpointValidationError WITHOUT modifying live state
    fp_live_f = compute_dual_branch_fingerprint(model2, "F")
    fp_live_s = compute_dual_branch_fingerprint(model2, "S")

    # 1. Wrong model_revision
    with pytest.raises(CheckpointValidationError):
        load_dual_checkpoint(model2, ckpt_dir, "tiny", "WRONG_REV", "o_proj_r8")
    assert compute_dual_branch_fingerprint(model2, "F") == fp_live_f

    # 2. Wrong placement
    with pytest.raises(CheckpointValidationError):
        load_dual_checkpoint(model2, ckpt_dir, "tiny", "rev1", "WRONG_PLACE")
    assert compute_dual_branch_fingerprint(model2, "S") == fp_live_s

    # 3. Corrupted shard byte
    bad_dir = tmp_path / "bad_corrupt"
    import shutil
    shutil.copytree(ckpt_dir, bad_dir)
    f_shard = bad_dir / "adapters" / "F.safetensors"
    raw = bytearray(f_shard.read_bytes())
    raw[-1] ^= 0xFF
    f_shard.write_bytes(bytes(raw))
    with pytest.raises(CheckpointValidationError):
        load_dual_checkpoint(model2, bad_dir, "tiny", "rev1", "o_proj_r8")
    assert compute_dual_branch_fingerprint(model2, "F") == fp_live_f

    # 4. Missing shard
    miss_dir = tmp_path / "bad_missing"
    shutil.copytree(ckpt_dir, miss_dir)
    (miss_dir / "adapters" / "S.safetensors").unlink()
    with pytest.raises(CheckpointValidationError):
        load_dual_checkpoint(model2, miss_dir, "tiny", "rev1", "o_proj_r8")
    assert compute_dual_branch_fingerprint(model2, "S") == fp_live_s
