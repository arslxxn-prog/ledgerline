"""Week 3: the review queue keeps the audit trail intact and feeds the report correctly."""
import time

import pandas as pd
import pytest

from ledgerline import review
from ledgerline.audit import AuditLog


@pytest.fixture
def run(tmp_path):
    """A tiny run: one confident repeat, one repeat sent to review, one refund sent to review, one error."""
    log = AuditLog(tmp_path / "audit.sqlite")
    common = dict(judge="llm", model="m", prompt_version="v1", input_hash="h")
    ids = {
        "auto": log.log(stage="repeat", ticket_id="T1", other_id="F1", verdict={"same_issue": True, "confidence": 0.9,
                        "reason": "same order"}, confidence=0.9, route="auto", **common),
        "rev_repeat": log.log(stage="repeat", ticket_id="T2", other_id="F2", verdict={"same_issue": False,
                              "confidence": 0.4, "reason": "unclear"}, confidence=0.4, route="review", **common),
        "rev_policy": log.log(stage="policy", ticket_id="T3", other_id="R3", verdict={"contradicts_policy": True,
                              "ai_quote": "anytime", "policy_quote": "30 days", "confidence": 0.5, "reason": "maybe"},
                              confidence=0.5, route="review", **common),
        "error": log.log(stage="repeat", ticket_id="T4", other_id="F4", route="error", error="timeout", **common),
    }
    log.commit()
    return review.connect(tmp_path / "audit.sqlite"), log.run_id, ids


def test_queue_holds_only_unreviewed_review_items(run):
    db, run_id, ids = run
    q = review.queue(db, run_id)
    assert set(q["decision_id"]) == {ids["rev_repeat"], ids["rev_policy"]}
    assert q["confidence"].is_monotonic_increasing  # least confident first

    review.record(db, ids["rev_repeat"], "Arslaan", True)
    assert set(review.queue(db, run_id)["decision_id"]) == {ids["rev_policy"]}


def test_pending_and_errors_do_not_count_until_a_human_decides(run):
    db, run_id, ids = run
    r = review.resolved(db, run_id).set_index("decision_id")
    assert r.loc[ids["auto"], ["source", "final_value"]].tolist() == ["auto", True]
    # Claude leaned True on the policy item, but it is unreviewed, so it must not count yet
    assert r.loc[ids["rev_policy"], ["source", "final_value"]].tolist() == ["pending", False]
    assert r.loc[ids["error"], ["source", "final_value"]].tolist() == ["error", False]


def test_human_decision_wins_and_latest_review_wins(run):
    db, run_id, ids = run
    review.record(db, ids["rev_repeat"], "Arslaan", True, "customer names the same order")
    time.sleep(0.01)
    review.record(db, ids["rev_repeat"], "Arslaan", False, "re-read: it is a new question")
    r = review.resolved(db, run_id).set_index("decision_id")
    assert r.loc[ids["rev_repeat"], "source"] == "human"
    assert not r.loc[ids["rev_repeat"], "final_value"]
    assert r.loc[ids["rev_repeat"], "note"] == "re-read: it is a new question"


def test_audit_log_is_insert_only(run):
    db, run_id, ids = run
    before = db.execute("SELECT verdict_json, route FROM decisions WHERE decision_id=?", (ids["rev_policy"],)).fetchone()
    review.record(db, ids["rev_policy"], "Arslaan", False)
    review.record(db, ids["rev_policy"], "Sam", True)
    after = db.execute("SELECT verdict_json, route FROM decisions WHERE decision_id=?", (ids["rev_policy"],)).fetchone()
    assert before == after  # the machine's verdict is untouched
    assert db.execute("SELECT COUNT(*) FROM overrides WHERE decision_id=?", (ids["rev_policy"],)).fetchone()[0] == 2


def test_record_refuses_anonymous_or_unknown(run):
    db, _, ids = run
    with pytest.raises(ValueError):
        review.record(db, ids["rev_repeat"], "  ", True)
    with pytest.raises(KeyError):
        review.record(db, "not-a-decision", "Arslaan", True)


def test_lookup_feeds_reconcile_style_judges(run):
    db, run_id, ids = run
    review.record(db, ids["rev_policy"], "Arslaan", True)
    r = review.resolved(db, run_id)
    pairs = pd.DataFrame({"ticket_id": ["T1", "T2", "T9"], "followup_ticket_id": ["F1", "F2", "F9"]})
    links = pd.DataFrame({"ticket_id": ["T3"], "refund_id": ["R3"]})
    assert review.lookup(r, "repeat", "followup_ticket_id")(pairs).tolist() == [True, False, False]  # T9 never judged
    assert review.lookup(r, "policy", "refund_id")(links).tolist() == [True]


def test_summary_counts_disagreements(run):
    db, run_id, ids = run
    review.record(db, ids["rev_repeat"], "Arslaan", True)    # Claude said False -> disagreement
    review.record(db, ids["rev_policy"], "Arslaan", True)    # Claude said True  -> agreement
    s = review.summary(review.resolved(db, run_id))
    assert s == {"auto": 1, "pending": 0, "human": 2, "errors": 1, "human_disagreed_with_claude": 1}
