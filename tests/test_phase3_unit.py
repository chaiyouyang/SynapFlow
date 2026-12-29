"""Phase 3 unit tests: SQLite WAL ledger, 100-fact dataset isolation, scorer, and WebUI API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from synapflow.dataset_p3 import (
    assert_template_families_disjoint,
    expand_deterministic_rewrites,
    generate_phase3_dataset,
    validate_rewrite_consistency,
)
from synapflow.eval_p3 import is_refusal, match_fact_answer, match_yes_no, score_predictions
from synapflow.ledger import FactLedger, LedgerConflictError
from synapflow.webui import create_app


def test_sqlite_wal_ledger_idempotency_conflict_and_point_in_time(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    ledger = FactLedger(db)
    mode = ledger._conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    e1 = ledger.record_event("evt1", "alpha-web", "test_command", "set", new_value="pnpm test", status="accepted")
    # Idempotent replay
    e1_dup = ledger.record_event("evt1", "alpha-web", "test_command", "set", new_value="pnpm test", status="accepted")
    assert e1["seq"] == e1_dup["seq"]

    # Conflict on different payload with same event_id
    with pytest.raises(LedgerConflictError):
        ledger.record_event("evt1", "alpha-web", "test_command", "set", new_value="DIFFERENT", status="accepted")

    # Correction and point-in-time read
    ledger.record_event("evt2", "alpha-web", "test_command", "correct", old_value="pnpm test", new_value="bun test", supersedes="evt1", status="accepted")
    assert ledger.get_active_facts(up_to_seq=e1["seq"])[("alpha-web", "test_command")]["value"] == "pnpm test"
    assert ledger.get_active_facts()[("alpha-web", "test_command")]["value"] == "bun test"

    # Retract removes from active
    ledger.record_event("evt3", "alpha-web", "test_command", "retract", old_value="bun test", supersedes="evt2", status="accepted")
    assert ("alpha-web", "test_command") not in ledger.get_active_facts()
    ledger.close()


def test_dataset_balance_disjoint_templates_and_rewrite_validation() -> None:
    assert_template_families_disjoint()
    ds = generate_phase3_dataset(seed=42)
    assert ds["num_facts"] == 100
    assert len(ds["events_init"]) == 100
    assert len(ds["unknown_probes"]) == 15
    assert all(cnt == 20 for cnt in ds["category_counts"].values())
    assert len(ds["earliest_10_fact_ids"]) == 10

    # Deterministic rewrites preserve scope & value and reject leaked old values
    pairs = expand_deterministic_rewrites("aurora-web", "test_command", "bun test", k=8, old_value="pnpm test")
    assert len(pairs) == 8
    with pytest.raises(ValueError):
        validate_rewrite_consistency("aurora-web", "test_command", "bun test", [("Wrong scope?", "bun test")])
    with pytest.raises(ValueError):
        validate_rewrite_consistency("aurora-web", "test_command", "bun test", [("For aurora-web?", "pnpm test")], old_value="pnpm test")


def test_eval_scorer_per_fact_aggregation() -> None:
    assert match_fact_answer("It runs `pnpm test`.", "pnpm test")
    assert not match_fact_answer("pnpm tester", "pnpm test")
    assert match_yes_no("No, it uses bun test.", "no")
    assert is_refusal("I don't have information about that project.")

    qs = [
        {"qid": "f1_raw", "fact_id": "f1", "q_type": "raw", "expected": "pnpm test"},
        {"qid": "f1_eval_0", "fact_id": "f1", "q_type": "eval_paraphrase", "expected": "pnpm test"},
        {"qid": "f1_eval_1", "fact_id": "f1", "q_type": "eval_paraphrase", "expected": "pnpm test"},
        {"qid": "f2_eval_0", "fact_id": "f2", "q_type": "eval_paraphrase", "expected": "pytest -q"},
    ]
    preds = {"f1_raw": "pnpm test", "f1_eval_0": "pnpm test", "f1_eval_1": "wrong", "f2_eval_0": "pytest -q"}
    m = score_predictions(qs, preds)
    # Per-fact voting: f1 = 0.5, f2 = 1.0 -> mean = 0.75 (NOT 2/3!)
    assert m["paraphrase_acc_fact_mean"] == 0.75
    assert m["paraphrase_acc_fact_all_pass"] == 0.5
    assert m["raw_acc"] == 1.0


class _MockRuntime:
    def __init__(self, tmp_path: Path) -> None:
        self.ledger = FactLedger(tmp_path / "mock.sqlite")
        self.active_version = "v0"
        self.closed_book_results: list[dict[str, Any]] = []

    def get_state_summary(self) -> dict[str, Any]:
        return {"model_id": "mock", "mode": "C", "active_version": self.active_version}

    def set_mode(self, mode: str) -> dict[str, Any]:
        return {"mode": mode}

    def clear_chat(self, sid: str | None = None) -> dict[str, Any]:
        return {"history_len": 0, "weights_preserved": True}

    def new_session(self) -> dict[str, Any]:
        return {"session_id": "s_1"}

    def stop_generation(self) -> dict[str, Any]:
        return {"stop_requested": True}

    def closed_book_retest(self, question: str, mode: str = "C", expected: str | None = None, **kw: Any) -> dict[str, Any]:
        return {"mode": mode, "answer": "pnpm test", "history_used": False, "retrieval_used": False, "kv_cache_reused": False}

    def learn_fact(self, **kw: Any) -> dict[str, Any]:
        return {"status": "accepted", "version_id": "v1"}

    def rollback_version(self, vid: str) -> dict[str, Any]:
        self.active_version = vid
        return {"ok": True, "active_version": vid}

    def get_curves_payload(self) -> dict[str, Any]:
        return {"write_pass_rate": {"passed": 0, "total": 0, "ratio": None}}

    def get_hardware_status(self) -> dict[str, Any]:
        return {"gpus": []}

    def get_sleep_status(self) -> dict[str, Any]:
        return {"enabled": False, "status": "未启用"}

    def get_growth_status(self) -> dict[str, Any]:
        return {"enabled": False, "status": "未启用"}

    def stream_chat(self, **kw: Any):
        yield "data: {\"type\":\"done\",\"reply\":\"ok\"}\n\n"


def test_webui_api_endpoints(tmp_path: Path) -> None:
    rt = _MockRuntime(tmp_path)
    client = TestClient(create_app(rt))
    assert client.get("/").status_code == 200
    assert client.get("/api/state").json()["active_version"] == "v0"
    assert client.get("/api/status/sleep").json()["enabled"] is False
    assert client.get("/api/status/growth").json()["enabled"] is False
    cb = client.post("/api/closed_book", json={"question": "q", "mode": "C"}).json()
    assert cb["history_used"] is False and cb["retrieval_used"] is False
    assert client.post("/api/versions/rollback", json={"version_id": "v0"}).json()["ok"] is True
    rt.ledger.close()
