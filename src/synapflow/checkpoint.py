"""Versioned sharded dual-branch checkpointing with transactional two-phase validation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from synapflow.dual_adapter import (
    BranchName,
    get_branch_state_dict,
    iter_dual_linears,
)
from synapflow.env import utc_now_iso


class CheckpointValidationError(RuntimeError):
    """Raised when a checkpoint fails integrity/schema verification; live state stays untouched."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    save_file(tensors, str(tmp))
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return {
        "path": str(target.name),
        "size_bytes": target.stat().st_size,
        "sha256": _sha256_file(target),
        "num_tensors": len(tensors),
    }


def _atomic_save_torch(obj: Any, target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(obj, str(tmp))
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return {
        "path": str(target.name),
        "size_bytes": target.stat().st_size,
        "sha256": _sha256_file(target),
    }


def save_dual_checkpoint(
    model: torch.nn.Module,
    ckpt_dir: str | Path,
    model_id: str,
    model_revision: str,
    branch_meta: dict[str, Any],
    version_id: str,
    parent_version: str | None = None,
    opt_F: torch.optim.Optimizer | None = None,
    opt_S: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Write F/S adapter shards and optional optimizer states FIRST, then atomically write manifest.json."""
    root = Path(ckpt_dir)
    adapters_dir = root / "adapters"
    optim_dir = root / "optim"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    shards: dict[str, Any] = {}
    for bname in ("F", "S"):
        sd = get_branch_state_dict(model, bname)  # type: ignore[arg-type]
        info = _atomic_save_safetensors(sd, adapters_dir / f"{bname}.safetensors")
        info["rel_path"] = f"adapters/{bname}.safetensors"
        shards[bname] = info

    if opt_F is not None:
        info = _atomic_save_torch(opt_F.state_dict(), optim_dir / "F.pt")
        info["rel_path"] = "optim/F.pt"
        shards["optim_F"] = info
    if opt_S is not None:
        info = _atomic_save_torch(opt_S.state_dict(), optim_dir / "S.pt")
        info["rel_path"] = "optim/S.pt"
        shards["optim_S"] = info

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "version_id": version_id,
        "parent_version": parent_version,
        "created_utc": utc_now_iso(),
        "model_id": model_id,
        "model_revision": model_revision,
        "placement_name": branch_meta["placement_name"],
        "target_modules": branch_meta["target_modules"],
        "rank": branch_meta["rank"],
        "alpha": branch_meta["alpha"],
        "scaling": branch_meta["scaling"],
        "dtype": branch_meta["dtype"],
        "branch_param_counts": {
            "F": branch_meta["params_F"],
            "S": branch_meta["params_S"],
        },
        "modules": branch_meta["modules"],
        "shards": shards,
    }
    _atomic_write_bytes(
        root / "manifest.json",
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    return manifest


def load_dual_checkpoint(
    model: torch.nn.Module,
    ckpt_dir: str | Path,
    expected_model_id: str,
    expected_model_revision: str,
    expected_placement_name: str,
    opt_F: torch.optim.Optimizer | None = None,
    opt_S: torch.optim.Optimizer | None = None,
    require_optim: bool = False,
) -> dict[str, Any]:
    """Two-phase transactional load: validate every shard & metadata BEFORE mutating model/optimizers."""
    root = Path(ckpt_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise CheckpointValidationError(f"Missing manifest.json in {root}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointValidationError(f"Corrupt manifest.json: {exc}") from exc

    if manifest.get("schema_version") != 1:
        raise CheckpointValidationError(f"Unsupported schema_version={manifest.get('schema_version')}")
    if manifest.get("model_id") != expected_model_id:
        raise CheckpointValidationError(
            f"model_id mismatch: manifest={manifest.get('model_id')} expected={expected_model_id}"
        )
    if manifest.get("model_revision") != expected_model_revision:
        raise CheckpointValidationError(
            f"model_revision mismatch: manifest={manifest.get('model_revision')} expected={expected_model_revision}"
        )
    if manifest.get("placement_name") != expected_placement_name:
        raise CheckpointValidationError(
            f"placement_name mismatch: manifest={manifest.get('placement_name')} expected={expected_placement_name}"
        )

    duals = dict(iter_dual_linears(model))
    if not duals:
        raise CheckpointValidationError("Target model has no DualSynapLinear modules attached")

    manifest_mods = manifest.get("modules", [])
    if len(manifest_mods) != len(duals):
        raise CheckpointValidationError(
            f"Module count mismatch: manifest={len(manifest_mods)} live={len(duals)}"
        )

    manifest_rank = int(manifest["rank"])
    manifest_alpha = float(manifest["alpha"])
    manifest_dtype = str(manifest["dtype"])
    for m_entry in manifest_mods:
        name = m_entry["name"]
        if name not in duals:
            raise CheckpointValidationError(f"Missing module in live model: {name}")
        live = duals[name]
        if live.in_features != int(m_entry["in_features"]) or live.out_features != int(m_entry["out_features"]):
            raise CheckpointValidationError(
                f"Shape mismatch on {name}: manifest=({m_entry['in_features']},{m_entry['out_features']}) live=({live.in_features},{live.out_features})"
            )
        if live.rank != manifest_rank:
            raise CheckpointValidationError(
                f"Rank mismatch on {name}: manifest={manifest_rank} live={live.rank}"
            )
        if abs(live.alpha - manifest_alpha) > 1e-9:
            raise CheckpointValidationError(
                f"Alpha mismatch on {name}: manifest={manifest_alpha} live={live.alpha}"
            )
        if str(live.branch_dtype) != manifest_dtype:
            raise CheckpointValidationError(
                f"Dtype mismatch on {name}: manifest={manifest_dtype} live={live.branch_dtype}"
            )

    shards = manifest.get("shards", {})
    staged_adapters: dict[BranchName, dict[str, torch.Tensor]] = {}
    for bname in ("F", "S"):
        if bname not in shards:
            raise CheckpointValidationError(f"Missing shard entry for branch {bname}")
        s_info = shards[bname]
        s_path = root / s_info["rel_path"]
        if not s_path.exists():
            raise CheckpointValidationError(f"Missing adapter shard file: {s_path}")
        actual_size = s_path.stat().st_size
        if actual_size != int(s_info["size_bytes"]):
            raise CheckpointValidationError(
                f"Size mismatch on {s_path.name}: actual={actual_size} expected={s_info['size_bytes']}"
            )
        actual_sha = _sha256_file(s_path)
        if actual_sha != s_info["sha256"]:
            raise CheckpointValidationError(
                f"SHA-256 mismatch on {s_path.name}: actual={actual_sha} expected={s_info['sha256']}"
            )
        try:
            sd = load_file(str(s_path), device="cpu")
        except Exception as exc:
            raise CheckpointValidationError(f"Failed to parse {s_path.name}: {exc}") from exc

        expected_keys = {f"{n}.A" for n in duals} | {f"{n}.B" for n in duals}
        if set(sd.keys()) != expected_keys:
            raise CheckpointValidationError(f"Key mismatch in {s_path.name}")

        for name, live in duals.items():
            b = live.get_branch(bname)
            ta, tb = sd[f"{name}.A"], sd[f"{name}.B"]
            if tuple(ta.shape) != tuple(b.A.shape) or tuple(tb.shape) != tuple(b.B.shape):
                raise CheckpointValidationError(f"Tensor shape mismatch for {bname}.{name}")
            if not (torch.isfinite(ta).all().item() and torch.isfinite(tb).all().item()):
                raise CheckpointValidationError(f"Non-finite weights detected in {bname}.{name}")
        staged_adapters[bname] = sd  # type: ignore[index]

    staged_optims: dict[str, Any] = {}
    for key, opt_obj in (("optim_F", opt_F), ("optim_S", opt_S)):
        if opt_obj is None and not require_optim:
            continue
        if key not in shards:
            raise CheckpointValidationError(f"Missing optimizer shard entry: {key}")
        s_info = shards[key]
        s_path = root / s_info["rel_path"]
        if not s_path.exists():
            raise CheckpointValidationError(f"Missing optimizer shard file: {s_path}")
        if s_path.stat().st_size != int(s_info["size_bytes"]):
            raise CheckpointValidationError(f"Size mismatch on {s_path.name}")
        if _sha256_file(s_path) != s_info["sha256"]:
            raise CheckpointValidationError(f"SHA-256 mismatch on {s_path.name}")
        try:
            opt_sd = torch.load(str(s_path), map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointValidationError(f"Failed to parse {s_path.name}: {exc}") from exc
        if opt_obj is not None:
            staged_optims[key] = opt_sd

    # Phase 2: commit into live model and optimizers (all checks already passed)
    with torch.no_grad():
        for bname in ("F", "S"):
            sd = staged_adapters[bname]  # type: ignore[index]
            for name, live in duals.items():
                b = live.get_branch(bname)
                b.A.copy_(sd[f"{name}.A"].to(device=b.A.device, dtype=b.A.dtype))
                b.B.copy_(sd[f"{name}.B"].to(device=b.B.device, dtype=b.B.dtype))

    if opt_F is not None and "optim_F" in staged_optims:
        opt_F.load_state_dict(staged_optims["optim_F"])
    if opt_S is not None and "optim_S" in staged_optims:
        opt_S.load_state_dict(staged_optims["optim_S"])

    return manifest
