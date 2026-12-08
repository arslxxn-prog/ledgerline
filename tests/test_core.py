"""Tests for the deterministic half. Run: pytest -q"""
import json

import pandas as pd
import pytest

from ledgerline.match import build_evidence, normalise_email
from ledgerline.metrics import naive_refund, naive_repeat, reconcile, rework_labour


def ticket(tid, created, closed, email="sam.smith@example.com", order="#1001", by="ai_agent",
           rework=False, name="Sam Smith"):
    return {"ticket_id": tid, "created_at": created, "closed_at": closed, "customer_name": name,
            "customer_email": email, "order_number": order, "channel": "email", "closed_by": by,
            "reopened": rework, "reassigned_to_human": rework, "tags": "wismo",
            "messages": json.dumps([])}


def refund(rid, when, order="#1001", email="sam.smith@example.com", amount=40.0):
    return {"refund_id": rid, "order_number": order, "customer_email": email, "created_at": when,
            "amount_gbp": amount, "reason": "return", "partial": False}


@pytest.mark.parametrize("raw,expected", [
    ("Sam.Smith@Example.com", "sam.smith@example.com"),
    (" sam.smith+support@example.com ", "sam.smith@example.com"),
    ("not-an-email", ""),
    (None, ""),
])
def test_normalise_email(raw, expected):
    assert normalise_email(raw) == expected


def test_repeat_window_includes_exactly_7_days_and_excludes_after():
    t = pd.DataFrame([
        ticket("A", "2026-11-01 09:00:00", "2026-11-01 10:00:00"),
        ticket("B", "2026-11-08 10:00:00", "2026-11-08 11:00:00", by="human"),  # exactly 7 days -> in
        ticket("C", "2026-11-08 10:01:00", "2026-11-08 11:00:00", by="human"),  # 7 days + 1 min -> out
    ])
    ev = build_evidence(t, pd.DataFrame([refund("R0", "2026-10-01 00:00:00")]))
    pairs = ev.repeat_pairs[ev.repeat_pairs.ticket_id == "A"]
    assert set(pairs.followup_ticket_id) == {"B"}


def test_refund_before_close_is_never_linked():
    t = pd.DataFrame([ticket("A", "2026-11-05 09:00:00", "2026-11-05 10:00:00")])
    r = pd.DataFrame([refund("R1", "2026-11-04 12:00:00"), refund("R2", "2026-11-06 12:00:00")])
    ev = build_evidence(t, r)
    assert list(ev.refund_links.refund_id) == ["R2"]


def test_followup_from_second_email_links_by_order_number():
    t = pd.DataFrame([
        ticket("A", "2026-11-01 09:00:00", "2026-11-01 10:00:00"),
        ticket("B", "2026-11-03 09:00:00", "2026-11-03 10:00:00", email="ssmith@mail.example.org", by="human"),
    ])
    ev = build_evidence(t, pd.DataFrame([refund("R0", "2026-10-01 00:00:00")]))
    row = ev.repeat_pairs.iloc[0]
    assert (row.followup_ticket_id, row.match_rule) == ("B", "order_number")


def test_ticket_with_several_reasons_counts_once_and_formula():
    ai = pd.DataFrame({"ticket_id": ["A", "B", "C", "D"], "rework": [True, False, False, False]})
    pairs = pd.DataFrame({"ticket_id": ["A", "B"], "followup_ticket_id": ["X", "Y"]})
    links = pd.DataFrame({"ticket_id": ["A"], "refund_id": ["R1"], "amount_gbp": [30.0]})
    rep, per_ticket = reconcile(ai, pairs, links, naive_repeat, naive_refund,
                                invoice_total=8.5, billed_resolutions=4, minutes_per_rework=9, hourly_agent_cost=20)
    assert rep.false_resolutions == 2          # A (three reasons) counts once, plus B
    assert rep.genuinely_completed == 2
    assert rep.rework_labour_gbp == 3.0        # 1 ticket x 9 min x £20/h
    assert rep.true_cost_per_completed_gbp == round((8.5 + 3.0) / 2, 4)
    assert rep.refund_exposure_gbp == 30.0
    assert rep.vendor_cost_per_resolution_gbp == 2.125


def test_refund_linked_to_two_tickets_is_counted_once_in_exposure():
    ai = pd.DataFrame({"ticket_id": ["A", "B"], "rework": [False, False]})
    links = pd.DataFrame({"ticket_id": ["A", "B"], "refund_id": ["R1", "R1"], "amount_gbp": [50.0, 50.0]})
    rep, _ = reconcile(ai, pd.DataFrame(columns=["ticket_id", "followup_ticket_id"]), links,
                       naive_repeat, naive_refund, invoice_total=2, billed_resolutions=2)
    assert rep.refund_exposure_gbp == 50.0


def test_rework_labour():
    assert rework_labour(388, 9, 28) == pytest.approx(1629.6)
