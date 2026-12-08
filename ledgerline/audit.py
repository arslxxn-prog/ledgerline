"""Append-only audit log: every judgement, who made it, from what input, and where it was routed.

The code only ever INSERTs. Human overrides (week 3 review queue) are new rows that reference
the decision they override, so the original machine decision is never lost.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT, logged_at TEXT, stage TEXT,
    ticket_id TEXT, other_id TEXT,
    judge TEXT, model TEXT, prompt_version TEXT, input_hash TEXT,
    verdict_json TEXT, confidence REAL, route TEXT, cached INTEGER, error TEXT
);
CREATE TABLE IF NOT EXISTS overrides (
    override_id TEXT PRIMARY KEY, decision_id TEXT REFERENCES decisions(decision_id),
    logged_at TEXT, reviewer TEXT, new_value INTEGER, note TEXT
);
"""


class AuditLog:
    def __init__(self, path: str | Path = "audit.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.run_id = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()  # judges run in a thread pool; sqlite writes must be serialised

    def log(self, *, stage, ticket_id, other_id, judge, model, prompt_version, input_hash,
            verdict=None, confidence=None, route, cached=False, error=None) -> str:
        decision_id = uuid.uuid4().hex
        row = (decision_id, self.run_id, datetime.now(timezone.utc).isoformat(), stage, ticket_id, other_id,
               judge, model, prompt_version, input_hash, json.dumps(verdict) if verdict else None,
               confidence, route, int(cached), error)
        with self._lock:
            self.db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
        return decision_id

    def commit(self):
        with self._lock:
            self.db.commit()

    def count(self, run_id: str | None = None) -> int:
        q, args = "SELECT COUNT(*) FROM decisions", ()
        if run_id:
            q, args = q + " WHERE run_id=?", (run_id,)
        return self.db.execute(q, args).fetchone()[0]
