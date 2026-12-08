"""Apply a judge to the evidence, route each decision, and log it.

Routing rule: a decision counts in the report only when its confidence clears the threshold
(route='auto'). Below it, the decision waits for a human (route='review'). A failed call is
quarantined (route='error') and reported, never silently dropped or guessed.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .audit import AuditLog
from .llm import input_hash
from .retrieval import best_section

ROLE = {"customer": "Customer", "ai": "AI", "agent": "Human agent"}


def format_conversation(messages_json: str) -> str:
    try:
        msgs = json.loads(messages_json)
    except (TypeError, json.JSONDecodeError):
        return str(messages_json)
    return "\n".join(f"{ROLE.get(m.get('role'), m.get('role'))}: {m.get('text', '')}" for m in msgs)


def _route(confidence: float, threshold: float) -> str:
    return "auto" if confidence >= threshold else "review"


def judge_repeats(pairs: pd.DataFrame, tickets: pd.DataFrame, judge, audit: AuditLog,
                  threshold: float = 0.6, workers: int = 4) -> pd.DataFrame:
    conv = tickets.set_index("ticket_id")["messages"].map(format_conversation).to_dict()
    version = getattr(judge, "prompt_version", "-")

    def one(row):
        original, followup = conv.get(row.ticket_id, ""), conv.get(row.followup_ticket_id, "")
        h = input_hash(original, followup, round(row.hours_after_close, 1))
        try:
            verdict, cached = judge.repeat(original, followup, row.hours_after_close)
            route = _route(verdict.confidence, threshold)
            audit.log(stage="repeat", ticket_id=row.ticket_id, other_id=row.followup_ticket_id, judge=judge.name,
                      model=judge.model, prompt_version=version, input_hash=h, verdict=verdict.model_dump(),
                      confidence=verdict.confidence, route=route, cached=cached)
            return verdict.same_issue, verdict.confidence, verdict.reason, route
        except Exception as e:  # quarantine, never guess
            audit.log(stage="repeat", ticket_id=row.ticket_id, other_id=row.followup_ticket_id, judge=judge.name,
                      model=judge.model, prompt_version=version, input_hash=h, route="error", error=repr(e)[:500])
            return None, None, repr(e)[:200], "error"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, pairs.itertuples(index=False)))
    audit.commit()
    out = pairs.copy()
    out[["same_issue", "confidence", "reason", "route"]] = pd.DataFrame(results, index=out.index)
    return out


def judge_refunds(links: pd.DataFrame, tickets: pd.DataFrame, refunds: pd.DataFrame, closed_at: pd.Series,
                  sections: dict[str, str], judge, audit: AuditLog, threshold: float = 0.6,
                  workers: int = 4) -> pd.DataFrame:
    conv = tickets.set_index("ticket_id")["messages"].map(format_conversation).to_dict()
    r_time = pd.to_datetime(refunds.set_index("refund_id")["created_at"], utc=True, format="mixed").dt.tz_localize(None)
    version = getattr(judge, "prompt_version", "-")

    def one(row):
        conversation = conv.get(row.ticket_id, "")
        heading, policy = best_section(conversation + " refund " + str(row.reason), sections)
        hours = (r_time[row.refund_id] - closed_at[row.ticket_id]).total_seconds() / 3600
        h = input_hash(conversation, heading, row.reason, row.amount_gbp, bool(row.partial))
        try:
            verdict, cached = judge.policy(f"## {heading}\n{policy}", conversation, str(row.reason),
                                           float(row.amount_gbp), bool(row.partial), hours)
            route = _route(verdict.confidence, threshold)
            audit.log(stage="policy", ticket_id=row.ticket_id, other_id=row.refund_id, judge=judge.name,
                      model=judge.model, prompt_version=version, input_hash=h, verdict=verdict.model_dump(),
                      confidence=verdict.confidence, route=route, cached=cached)
            return verdict.contradicts_policy, verdict.confidence, verdict.reason, route, heading
        except Exception as e:
            audit.log(stage="policy", ticket_id=row.ticket_id, other_id=row.refund_id, judge=judge.name,
                      model=judge.model, prompt_version=version, input_hash=h, route="error", error=repr(e)[:500])
            return None, None, repr(e)[:200], "error", heading

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, links.itertuples(index=False)))
    audit.commit()
    out = links.copy()
    out[["ai_caused", "confidence", "reason", "route", "policy_section"]] = pd.DataFrame(results, index=out.index)
    return out


def counted(judged: pd.DataFrame, col: str):
    """Judge function for metrics.reconcile: only confident ('auto') positive decisions count."""
    flags = (judged[col].fillna(False).astype(bool) & judged["route"].eq("auto"))
    return lambda frame: flags.reindex(frame.index).fillna(False)
