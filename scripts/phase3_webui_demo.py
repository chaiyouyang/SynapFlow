#!/usr/bin/env python3
"""Phase 3 WebUI End-to-End Acceptance Demo + Restart/Rollback + Standalone Parity + Screenshots."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from synapflow.env import get_git_sha, is_git_dirty, load_yaml, utc_now_iso


def _wait_ready(url: str, timeout: float = 120.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            r = httpx.get(f"{url}/api/state", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"WebUI did not become ready at {url}")


def _launch_server(config: str, demo_dir: Path, port: int) -> subprocess.Popen:
    env = {**os.environ, "USE_HUB_KERNELS": "0"}
    return subprocess.Popen(
        [sys.executable, "scripts/run_webui.py", "--config", config, "--host", "127.0.0.1", "--port", str(port), "--demo-dir", str(demo_dir)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _standalone_eval(config: str, ckpt_dir: Path, questions: list[dict[str, Any]], tmp_dir: Path, tag: str) -> dict[str, str]:
    q_path = tmp_dir / f"{tag}_q.json"
    o_path = tmp_dir / f"{tag}_o.json"
    q_path.write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, "scripts/phase3_closed_book_worker.py",
            "--config", config, "--placement", "o_proj_r128", "--mode", "C",
            "--checkpoint-dir", str(ckpt_dir),
            "--questions-json", str(q_path), "--out-json", str(o_path),
            "--device", "0", "--max-new-tokens", "24",
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Standalone worker failed: {proc.stderr[-1000:]}")
    return json.loads(o_path.read_text(encoding="utf-8"))


def _capture_screenshots(url: str, shots_dir: Path) -> list[str]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        print(f"[shots] playwright unavailable: {exc}")
        return saved

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(url, wait_until="networkidle")
        page.wait_for_timeout(1200)

        # Populate live chat & A vs C closed-book card on Tab 1 for screenshot
        page.fill("#cb-question", "Audit query: provide the active test command belonging to aurora-web.")
        page.fill("#cb-expected", "pnpm test")
        page.click("#btn-cb-ab")
        page.wait_for_timeout(3500)
        p1 = shots_dir / "01_chat_closed_book.png"
        page.screenshot(path=str(p1), full_page=True)
        saved.append(str(p1))

        # Tab 2: Memory & Correction
        page.click('nav.tabs button[data-tab="memory"]')
        page.wait_for_timeout(1000)
        p2 = shots_dir / "02_memory_ledger.png"
        page.screenshot(path=str(p2), full_page=True)
        saved.append(str(p2))

        # Tab 3: Weights & Learning Curves
        page.click('nav.tabs button[data-tab="curves"]')
        page.wait_for_timeout(1000)
        p3 = shots_dir / "03_weights_curves.png"
        page.screenshot(path=str(p3), full_page=True)
        saved.append(str(p3))

        # Tab 4: Dual GPU & Reserved Phase 4/5
        page.click('nav.tabs button[data-tab="hardware"]')
        page.wait_for_timeout(1000)
        p4 = shots_dir / "04_gpu_status.png"
        page.screenshot(path=str(p4), full_page=True)
        saved.append(str(p4))

        # Tab 5: Versions & Rollback
        page.click('nav.tabs button[data-tab="versions"]')
        page.wait_for_timeout(1000)
        p5 = shots_dir / "05_versions_rollback.png"
        page.screenshot(path=str(p5), full_page=True)
        saved.append(str(p5))

        browser.close()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--out", default="/data/synapflow/runs/phase3_out/03_webui_acceptance.json")
    parser.add_argument("--shots-dir", default="/data/synapflow/runs/phase3_out/screenshots")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    demo_dir = Path(cfg["paths"]["webui_demo_dir"])
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/data/synapflow/runs/phase3_out/parity_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    url = f"http://127.0.0.1:{args.port}"
    q_web = "Audit query: provide the active test command belonging to aurora-web."
    q_api = "Audit query: provide the active test command belonging to aurora-api."
    report: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "steps": {},
    }

    print("[webui-demo] 1/6 launching live WebUI server...")
    proc = _launch_server(args.config, demo_dir, args.port)
    try:
        _wait_ready(url)
        client = httpx.Client(base_url=url, timeout=120.0)

        # Step A: Record frozen base A answers
        a_web = client.post("/api/closed_book", json={"question": q_web, "mode": "A"}).json()
        a_api = client.post("/api/closed_book", json={"question": q_api, "mode": "A"}).json()
        report["steps"]["baseline_A"] = {"aurora_web": a_web["answer"], "aurora_api": a_api["answer"]}
        print(f"  A baseline: web={a_web['answer']!r}, api={a_api['answer']!r}")

        # Step B: Teach two similar projects with distinct commands
        r_v1 = client.post("/api/facts/learn", json={"scope": "aurora-web", "fact_key": "test_command", "new_value": "pnpm test", "strategy": "template_plus_anchor"}).json()
        r_v2 = client.post("/api/facts/learn", json={"scope": "aurora-api", "fact_key": "test_command", "new_value": "pytest -q", "strategy": "template_plus_anchor"}).json()
        report["steps"]["learn_v1_v2"] = {"v1": r_v1["version_id"], "v2": r_v2["version_id"], "v1_status": r_v1["status"], "v2_status": r_v2["status"]}
        print(f"  taught v1={r_v1['version_id']} ({r_v1['status']}), v2={r_v2['version_id']} ({r_v2['status']})")

        # Clear history & closed-book paraphrase compare A vs C
        client.post("/api/chat/clear", json={})
        c_web_v2 = client.post("/api/closed_book", json={"question": q_web, "mode": "C", "expected": "pnpm test", "scope": "aurora-web", "fact_key": "test_command"}).json()
        c_api_v2 = client.post("/api/closed_book", json={"question": q_api, "mode": "C", "expected": "pytest -q", "scope": "aurora-api", "fact_key": "test_command"}).json()
        report["steps"]["closed_book_v2"] = {"aurora_web": c_web_v2, "aurora_api": c_api_v2}
        print(f"  v2 closed-book: web={c_web_v2['answer']!r} (ok={c_web_v2['correct']}), api={c_api_v2['answer']!r} (ok={c_api_v2['correct']})")

        # Step C: Correct aurora-web -> bun test (v3)
        r_v3 = client.post("/api/facts/learn", json={"scope": "aurora-web", "fact_key": "test_command", "op": "correct", "old_value": "pnpm test", "new_value": "bun test", "strategy": "template_plus_anchor"}).json()
        c_web_v3 = client.post("/api/closed_book", json={"question": q_web, "mode": "C", "expected": "bun test", "scope": "aurora-web", "fact_key": "test_command"}).json()
        c_api_v3 = client.post("/api/closed_book", json={"question": q_api, "mode": "C", "expected": "pytest -q", "scope": "aurora-api", "fact_key": "test_command"}).json()
        report["steps"]["correct_v3"] = {"version": r_v3["version_id"], "aurora_web": c_web_v3, "aurora_api": c_api_v3}
        print(f"  v3 closed-book: web={c_web_v3['answer']!r} (ok={c_web_v3['correct']}), api={c_api_v3['answer']!r} (ok={c_api_v3['correct']})")

        # Capture real screenshots across all 5 tabs while live v3 state is loaded
        print("[webui-demo] 2/6 capturing real Playwright screenshots...")
        shots = _capture_screenshots(url, Path(args.shots_dir))
        report["screenshots"] = shots
        print(f"  saved {len(shots)} screenshots")

        # Shutdown server for restart test
        proc.terminate()
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    # Step D: Restart server completely and retest v3 closed-book + rollback to v2
    print("[webui-demo] 3/6 restarting WebUI server & verifying v3 persistence...")
    proc2 = _launch_server(args.config, demo_dir, args.port)
    try:
        _wait_ready(url)
        client2 = httpx.Client(base_url=url, timeout=120.0)
        st_after = client2.get("/api/state").json()
        c_web_r = client2.post("/api/closed_book", json={"question": q_web, "mode": "C", "expected": "bun test", "scope": "aurora-web", "fact_key": "test_command"}).json()
        c_api_r = client2.post("/api/closed_book", json={"question": q_api, "mode": "C", "expected": "pytest -q", "scope": "aurora-api", "fact_key": "test_command"}).json()
        report["steps"]["after_restart_v3"] = {"active_version": st_after["active_version"], "aurora_web": c_web_r["answer"], "aurora_api": c_api_r["answer"]}
        print(f"  after restart ({st_after['active_version']}): web={c_web_r['answer']!r}, api={c_api_r['answer']!r}")

        print("[webui-demo] 4/6 rolling back to v2 & retesting...")
        rb = client2.post("/api/versions/rollback", json={"version_id": "v2"}).json()
        c_web_rb = client2.post("/api/closed_book", json={"question": q_web, "mode": "C", "expected": "pnpm test", "scope": "aurora-web", "fact_key": "test_command"}).json()
        c_api_rb = client2.post("/api/closed_book", json={"question": q_api, "mode": "C", "expected": "pytest -q", "scope": "aurora-api", "fact_key": "test_command"}).json()
        report["steps"]["after_rollback_v2"] = {"rollback": rb, "aurora_web": c_web_rb["answer"], "aurora_api": c_api_rb["answer"]}
        print(f"  after rollback ({rb['active_version']}): web={c_web_rb['answer']!r}, api={c_api_rb['answer']!r}")

        proc2.terminate()
        proc2.wait(timeout=20)
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=10)

    # Step E: Cross-verify v3 and v2 using standalone closed_book_worker.py (ZERO WebUI/ledger access)
    print("[webui-demo] 5/6 standalone closed_book_worker parity cross-check...")
    qs_parity = [{"qid": "web", "question": q_web}, {"qid": "api", "question": q_api}]
    sv3 = _standalone_eval(args.config, demo_dir / "checkpoints" / "v3", qs_parity, tmp_dir, "parity_v3")
    sv2 = _standalone_eval(args.config, demo_dir / "checkpoints" / "v2", qs_parity, tmp_dir, "parity_v2")
    parity_v3 = (sv3["web"] == report["steps"]["after_restart_v3"]["aurora_web"]) and (sv3["api"] == report["steps"]["after_restart_v3"]["aurora_api"])
    parity_v2 = (sv2["web"] == report["steps"]["after_rollback_v2"]["aurora_web"]) and (sv2["api"] == report["steps"]["after_rollback_v2"]["aurora_api"])
    report["steps"]["standalone_parity"] = {
        "v3_standalone": sv3,
        "v3_match": parity_v3,
        "v2_standalone": sv2,
        "v2_match": parity_v2,
    }
    print(f"  parity v3={parity_v3} {sv3}, v2={parity_v2} {sv2}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[webui-demo] 6/6 done -> {out_path}")


if __name__ == "__main__":
    main()
