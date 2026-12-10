"""Human review queue: the decisions Claude was not confident about, and what a person decided.

Rules this module keeps:
  - The audit log is insert-only. A human decision is a NEW row in `overrides` that points at the
    machine decision; the machine's original verdict is never edited or deleted.
  - If an item is reviewed twice, the latest human decision wins (and both stay on record).
  - An item still waiting for review does NOT count in the report. Unreviewed means "not proven".

The Streamlit app (app.py) is a thin screen on top of these functions, so they can be tested
without a browser.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Which field of the stored verdict holds the yes/no answer, per stage.
VALUE_FIELD = {"repeat": "same_issue", "policy": "contradicts_policy"}
QUESTION = {
    "repeat": "Is the follow-up the SAME problem the AI claimed to have resolved?",
    "policy": "Did the AI's answer contradict the refund policy (so the refund is the AI's fault)?",
}


def connect(path: str | Path = "runs/audit.sqlite") -> sqlite3.Connection:
    from .audit import SCHEMA  # make sure both tables exist, even on an empty database

    db = sqlite3.connect(path, check_same_thread=False)
    db.executescript(SCHEMA)
    return db


def runs(db: sqlite3.Connection) -> pd.DataFrame:
    """One row per evaluation run, newest first, with how many items it sent to review."""
    return pd.read_sql_query(
        """SELECT run_id, MAX(judge) AS judge, MAX(model) AS model, MIN(logged_at) AS started,
                  COUNT(*) AS decisions, SUM(route = 'review') AS review, SUM(route = 'error') AS errors
           FROM decisions GROUP BY run_id ORDER BY started DESC""", db)


def _decisions(db: sqlite3.Connection, run_id: str) -> pd.DataFrame:
    """Every decision in a run, joined to the LATEST human override (if any)."""
    df = pd.read_sql_query(
        """SELECT d.decision_id, d.stage, d.ticket_id, d.other_id, d.verdict_json, d.confidence, d.route,
                  o.new_value AS human_value, o.reviewer, o.note, o.logged_at AS reviewed_at
           FROM decisions d
           LEFT JOIN (
               SELECT * FROM overrides o1
               WHERE logged_at = (SELECT MAX(logged_at) FROM overrides o2 WHERE o2.decision_id = o1.decision_id)
           ) o ON o.decision_id = d.decision_id
           WHERE d.run_id = ?
           ORDER BY d.stage, d.confidence""", db, params=(run_id,))
    verdicts = df["verdict_json"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})  # NULL for errors
    df["machine_value"] = [v.get(VALUE_FIELD.get(st, ""), None) for v, st in zip(verdicts, df["stage"])]
    df["reason"] = verdicts.map(lambda v: v.get("reason", ""))
    df["ai_quote"] = verdicts.map(lambda v: v.get("ai_quote", ""))
    df["policy_quote"] = verdicts.map(lambda v: v.get("policy_quote", ""))
    return df.drop(columns="verdict_json")


def queue(db: sqlite3.Connection, run_id: str) -> pd.DataFrame:
    """Items routed to review that nobody has decided yet, least confident first."""
    df = _decisions(db, run_id)
    q = df[(df["route"] == "review") & df["human_value"].isna()]
    return q.sort_values("confidence", kind="stable").reset_index(drop=True)


def record(db: sqlite3.Connection, decision_id: str, reviewer: str, value: bool, note: str = "") -> str:
    """Store a human decision as a new row. Never updates or deletes anything."""
    if not reviewer.strip():
        raise ValueError("reviewer name is required, so every decision has an owner")
    known = db.execute("SELECT 1 FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
    if not known:
        raise KeyError(f"unknown decision {decision_id}")
    override_id = uuid.uuid4().hex
    db.execute("INSERT INTO overrides VALUES (?,?,?,?,?,?)",
               (override_id, decision_id, datetime.now(timezone.utc).isoformat(), reviewer.strip(),
                int(bool(value)), note.strip()))
    db.commit()
    return override_id


def resolved(db: sqlite3.Connection, run_id: str, include_human: bool = True) -> pd.DataFrame:
    """The final answer for every decision, and where it came from.

    include_human=False gives the 'before review' picture: what the report says on Claude alone.

    source = 'human'   a reviewer decided (overrides the machine, whatever its route)
             'auto'    Claude was confident enough; its answer stands
             'pending' sent to review, nobody has decided yet -> counts as False
             'error'   the call failed and was quarantined -> counts as False
    """
    df = _decisions(db, run_id)
    if not include_human:
        df[["human_value", "reviewer", "note", "reviewed_at"]] = None
    source = pd.Series("auto", index=df.index)
    source[df["route"] == "review"] = "pending"
    source[df["route"] == "error"] = "error"
    source[df["human_value"].notna()] = "human"
    value = df["machine_value"].fillna(False).astype(bool)
    value[source.isin(["pending", "error"])] = False
    human = df["human_value"].notna()
    value[human] = df.loc[human, "human_value"].astype(int).astype(bool)
    df["source"], df["final_value"] = source, value
    return df


def lookup(resolved_df: pd.DataFrame, stage: str, pair_col: str):
    """Build a judge function for metrics.reconcile from the resolved decisions of one stage.

    pair_col is the candidate table's second key: 'followup_ticket_id' (repeats) or 'refund_id'.
    A candidate the run never judged (e.g. the run used --limit) counts as False.
    """
    r = resolved_df[resolved_df["stage"] == stage]
    answers = {(t, o): v for t, o, v in zip(r["ticket_id"], r["other_id"], r["final_value"])}

    def judge(frame: pd.DataFrame) -> pd.Series:
        return pd.Series([answers.get((t, o), False) for t, o in zip(frame["ticket_id"], frame[pair_col])],
                         index=frame.index)
    return judge


def summary(resolved_df: pd.DataFrame) -> dict:
    s = resolved_df["source"].value_counts()
    reviewed = resolved_df[resolved_df["source"] == "human"]
    flipped = int((reviewed["human_value"].astype(bool) != reviewed["machine_value"].fillna(False).astype(bool)).sum())
    return {"auto": int(s.get("auto", 0)), "pending": int(s.get("pending", 0)), "human": int(s.get("human", 0)),
            "errors": int(s.get("error", 0)), "human_disagreed_with_claude": flipped}


def reports(db: sqlite3.Connection, run_id: str, data_dir: str | Path = "data") -> dict:
    """The cost report three ways: the judge alone, judge + human reviews, and the answer key.

    The answer key only exists for the synthetic data (truth_*.csv). With real exports it is skipped.
    """
    from .match import build_evidence
    from .metrics import oracle_refund, oracle_repeat, reconcile

    d = Path(data_dir)
    tickets = pd.read_csv(d / "tickets.csv", dtype={"order_number": str})
    refunds = pd.read_csv(d / "refunds.csv")
    invoice = pd.read_csv(d / "invoice.csv").iloc[0]
    ev = build_evidence(tickets, refunds)
    common = dict(invoice_total=float(invoice["total"]), billed_resolutions=int(invoice["ai_resolutions_billed"]))

    out = {}
    for label, include_human in [("Before review", False), ("After review", True)]:
        r = resolved(db, run_id, include_human=include_human)
        out[label], _ = reconcile(ev.ai_tickets, ev.repeat_pairs, ev.refund_links,
                                  lookup(r, "repeat", "followup_ticket_id"), lookup(r, "policy", "refund_id"), **common)
    if (d / "truth_pairs.csv").exists() and (d / "truth_refunds.csv").exists():
        out["Answer key"], _ = reconcile(ev.ai_tickets, ev.repeat_pairs, ev.refund_links,
                                         oracle_repeat(pd.read_csv(d / "truth_pairs.csv")),
                                         oracle_refund(pd.read_csv(d / "truth_refunds.csv")), **common)
    return out
