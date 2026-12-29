"""SQLite WAL single-source-of-truth ledger for events, active facts, and version metadata."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from synapflow.env import utc_now_iso


class LedgerConflictError(RuntimeError):
    """Raised when an event_id is reused with a different payload hash."""


def compute_payload_hash(
    scope: str,
    fact_key: str,
    op: str,
    old_value: str | None,
    new_value: str | None,
    supersedes: str | None = None,
) -> str:
    payload = {
        "scope": scope,
        "fact_key": fact_key,
        "op": op,
        "old_value": old_value,
        "new_value": new_value,
        "supersedes": supersedes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FactLedger:
    """Single-writer SQLite WAL ledger tracking confirmed events, current facts, and versions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    scope TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    op TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT,
                    supersedes TEXT,
                    payload_hash TEXT NOT NULL,
                    strategy TEXT,
                    status TEXT NOT NULL,
                    reason TEXT,
                    version_id TEXT,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS current_facts (
                    scope TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    active_event_id TEXT NOT NULL,
                    value TEXT,
                    retracted INTEGER NOT NULL DEFAULT 0,
                    version_seq INTEGER NOT NULL,
                    updated_utc TEXT NOT NULL,
                    PRIMARY KEY (scope, fact_key)
                );

                CREATE TABLE IF NOT EXISTS versions (
                    version_id TEXT PRIMARY KEY,
                    parent_version TEXT,
                    event_seq INTEGER,
                    event_id TEXT,
                    scope TEXT,
                    fact_key TEXT,
                    ckpt_dir TEXT NOT NULL,
                    placement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metrics_json TEXT,
                    created_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def record_event(
        self,
        event_id: str,
        scope: str,
        fact_key: str,
        op: str,
        old_value: str | None = None,
        new_value: str | None = None,
        supersedes: str | None = None,
        strategy: str | None = None,
        status: str = "pending",
        reason: str | None = None,
        commit_fact: bool = True,
    ) -> dict[str, Any]:
        """Atomically append an event and optionally update current_facts.

        Idempotent if event_id already exists with identical payload_hash.
        Raises LedgerConflictError if event_id exists with different payload_hash.
        """
        ph = compute_payload_hash(scope, fact_key, op, old_value, new_value, supersedes)
        now = utc_now_iso()
        with self._conn:
            existing = self._conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing is not None:
                if existing["payload_hash"] != ph:
                    raise LedgerConflictError(
                        f"event_id={event_id!r} already exists with different payload_hash"
                    )
                return dict(existing)

            cur = self._conn.execute(
                """
                INSERT INTO events (
                    event_id, scope, fact_key, op, old_value, new_value,
                    supersedes, payload_hash, strategy, status, reason,
                    version_id, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    event_id,
                    scope,
                    fact_key,
                    op,
                    old_value,
                    new_value,
                    supersedes,
                    ph,
                    strategy,
                    status,
                    reason,
                    now,
                    now,
                ),
            )
            seq = int(cur.lastrowid)
            if commit_fact and op in ("set", "correct", "retract"):
                retracted = 1 if op == "retract" else 0
                val = None if retracted else new_value
                self._conn.execute(
                    """
                    INSERT INTO current_facts (scope, fact_key, active_event_id, value, retracted, version_seq, updated_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope, fact_key) DO UPDATE SET
                        active_event_id = excluded.active_event_id,
                        value = excluded.value,
                        retracted = excluded.retracted,
                        version_seq = excluded.version_seq,
                        updated_utc = excluded.updated_utc
                    """,
                    (scope, fact_key, event_id, val, retracted, seq, now),
                )
            row = self._conn.execute("SELECT * FROM events WHERE seq = ?", (seq,)).fetchone()
            return dict(row)

    def update_event_status(
        self,
        event_id: str,
        status: str,
        reason: str | None = None,
        version_id: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE events
                SET status = ?, reason = COALESCE(?, reason), version_id = COALESCE(?, version_id), updated_utc = ?
                WHERE event_id = ?
                """,
                (status, reason, version_id, now, event_id),
            )

    def register_version(
        self,
        version_id: str,
        ckpt_dir: str | Path,
        placement: str,
        parent_version: str | None = None,
        event_seq: int | None = None,
        event_id: str | None = None,
        scope: str | None = None,
        fact_key: str | None = None,
        status: str = "committed",
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        metrics_json = json.dumps(metrics, ensure_ascii=False) if metrics is not None else None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO versions (
                    version_id, parent_version, event_seq, event_id, scope, fact_key,
                    ckpt_dir, placement, status, metrics_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version_id) DO UPDATE SET
                    status = excluded.status,
                    metrics_json = excluded.metrics_json,
                    ckpt_dir = excluded.ckpt_dir
                """,
                (
                    version_id,
                    parent_version,
                    event_seq,
                    event_id,
                    scope,
                    fact_key,
                    str(ckpt_dir),
                    placement,
                    status,
                    metrics_json,
                    now,
                ),
            )

    def set_active_version(self, version_id: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO meta (key, value) VALUES ('active_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (version_id,),
            )

    def get_active_version(self) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'active_version'").fetchone()
        return str(row["value"]) if row else None

    def get_active_facts(self, up_to_seq: int | None = None) -> dict[tuple[str, str], dict[str, Any]]:
        """Point-in-time reconstruction of valid non-retracted facts (Group B RAG / admin view ONLY)."""
        if up_to_seq is None:
            rows = self._conn.execute(
                "SELECT * FROM current_facts WHERE retracted = 0 ORDER BY scope, fact_key"
            ).fetchall()
            return {(r["scope"], r["fact_key"]): dict(r) for r in rows}

        rows = self._conn.execute(
            "SELECT * FROM events WHERE seq <= ? ORDER BY seq ASC", (int(up_to_seq),)
        ).fetchall()
        facts: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            if r["op"] not in ("set", "correct", "retract"):
                continue
            key = (r["scope"], r["fact_key"])
            if r["op"] == "retract":
                facts.pop(key, None)
            else:
                facts[key] = {
                    "scope": r["scope"],
                    "fact_key": r["fact_key"],
                    "active_event_id": r["event_id"],
                    "value": r["new_value"],
                    "retracted": 0,
                    "version_seq": r["seq"],
                    "updated_utc": r["updated_utc"],
                }
        return facts

    def list_events(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM events ORDER BY seq DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]

    def list_versions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM versions ORDER BY rowid DESC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d["metrics_json"]) if d.get("metrics_json") else None
            out.append(d)
        return out

    def get_version(self, version_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["metrics"] = json.loads(d["metrics_json"]) if d.get("metrics_json") else None
        return d

    def stats(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) as cnt FROM events GROUP BY status"
        ).fetchall()
        by_status = {r["status"]: int(r["cnt"]) for r in rows}
        total = sum(by_status.values())
        return {"total": total, **by_status}
