#!/usr/bin/env python3
"""Launch the SynapFlow Phase 3 Chinese WebUI on localhost (127.0.0.1:7860)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from synapflow.env import load_yaml
from synapflow.runtime import SynapFlowDemoRuntime
from synapflow.webui import create_app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--demo-dir", default="/data/synapflow/runs/webui_demo")
    parser.add_argument("--placement", default="o_proj_r128")
    args = parser.parse_args()

    os.environ.setdefault("USE_HUB_KERNELS", "0")
    cfg = load_yaml(args.config)
    place = cfg["placements"][args.placement]

    runtime = SynapFlowDemoRuntime(
        model_id=cfg["model"]["model_id"],
        model_revision=cfg["model"]["model_revision"],
        placement_name=args.placement,
        target_modules=list(place["target_modules"]),
        rank=int(place["rank"]),
        alpha=float(place["alpha"]),
        demo_dir=Path(args.demo_dir),
        device_index=0,
        lr=float(cfg["online"]["lr"]),
        seed=int(cfg["seed"]),
    )
    app = create_app(runtime)
    print(f"[SynapFlow WebUI] serving on http://{args.host}:{args.port} (demo_dir={args.demo_dir})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
