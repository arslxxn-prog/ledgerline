"""Formulas. Pure functions, no I/O, no LLM: easy to test and to audit.

A ticket is a false resolution if ANY of these hold:
  - a repeat contact judged to be the same issue
  - human rework
  - a refund judged to be caused by an AI error
Each ticket counts once, however many reasons it has.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import pandas as pd

# A judge answers one question per candidate row and returns True/False.
RepeatJudge = Callable[[pd.DataFrame], pd.Series]   # rows of repeat_pairs -> same_issue?
RefundJudge = Callable[[pd.DataFrame], pd.Series]   # rows of refund_links -> ai_caused?


@dataclass
class Report:
    ai_closed: int
    false_resolutions: int
    same_issue_repeats: int
    rework_tickets: int
    ai_caused_refund_tickets: int
    genuinely_completed: int
    false_resolution_rate: float
    ai_invoice_gbp: float
    rework_labour_gbp: float
    refund_exposure_gbp: float
    vendor_cost_per_resolution_gbp: float
    true_cost_per_completed_gbp: float

    def as_dict(self):
        return asdict(self)


def rework_labour(n_tickets: int, minutes_per_ticket: float, hourly_cost: float) -> float:
    return n_tickets * minutes_per_ticket / 60 * hourly_cost


def reconcile(ai_tickets: pd.DataFrame, repeat_pairs: pd.DataFrame, refund_links: pd.DataFrame,
              judge_repeat: RepeatJudge, judge_refund: RefundJudge,
              invoice_total: float, billed_resolutions: int,
              minutes_per_rework: float = 9, hourly_agent_cost: float = 22) -> tuple[Report, pd.DataFrame]:
    """Returns the report and a per-ticket table (the drill-down a reviewer verifies)."""
    tickets = ai_tickets[["ticket_id"]].copy()

    same = repeat_pairs[judge_repeat(repeat_pairs).astype(bool).values] if len(repeat_pairs) else repeat_pairs
    caused = refund_links[judge_refund(refund_links).astype(bool).values] if len(refund_links) else refund_links

    tickets["same_issue_repeat"] = tickets["ticket_id"].isin(set(same["ticket_id"]))
    tickets["human_rework"] = tickets["ticket_id"].isin(set(ai_tickets.loc[ai_tickets["rework"], "ticket_id"]))
    tickets["ai_caused_refund"] = tickets["ticket_id"].isin(set(caused["ticket_id"]))
    tickets["false_resolution"] = tickets[["same_issue_repeat", "human_rework", "ai_caused_refund"]].any(axis=1)

    n = len(tickets)
    n_false = int(tickets["false_resolution"].sum())
    completed = n - n_false
    n_rework = int(tickets["human_rework"].sum())
    labour = rework_labour(n_rework, minutes_per_rework, hourly_agent_cost)
    # a refund linked to several tickets is still one refund
    exposure = float(caused.drop_duplicates("refund_id")["amount_gbp"].sum()) if len(caused) else 0.0

    report = Report(
        ai_closed=n,
        false_resolutions=n_false,
        same_issue_repeats=int(tickets["same_issue_repeat"].sum()),
        rework_tickets=n_rework,
        ai_caused_refund_tickets=int(tickets["ai_caused_refund"].sum()),
        genuinely_completed=completed,
        false_resolution_rate=n_false / n if n else 0.0,
        ai_invoice_gbp=invoice_total,
        rework_labour_gbp=round(labour, 2),
        refund_exposure_gbp=round(exposure, 2),
        vendor_cost_per_resolution_gbp=round(invoice_total / billed_resolutions, 4) if billed_resolutions else 0.0,
        true_cost_per_completed_gbp=round((invoice_total + labour) / completed, 4) if completed else float("inf"),
    )
    return report, tickets


# --- Baseline judges (week 1). The LLM judges arrive in week 2 and must beat 'naive'. ---

def naive_repeat(pairs: pd.DataFrame) -> pd.Series:
    """Every repeat contact counts as a failure: what simple scripts (and the brief) do."""
    return pd.Series(True, index=pairs.index)


def naive_refund(links: pd.DataFrame) -> pd.Series:
    """Every refund after an AI close counts as caused by the AI."""
    return pd.Series(True, index=links.index)


def oracle_repeat(truth_pairs: pd.DataFrame) -> RepeatJudge:
    """Uses ground truth. Pairs the generator did not plant are coincidental tickets: not the same issue."""
    same = set(map(tuple, truth_pairs.loc[truth_pairs["same_issue"], ["ticket_id", "followup_ticket_id"]].values))
    return lambda pairs: pd.Series([(a, b) in same for a, b in zip(pairs["ticket_id"], pairs["followup_ticket_id"])], index=pairs.index)


def oracle_refund(truth_refunds: pd.DataFrame) -> RefundJudge:
    """Judged per (ticket, refund) pair: a refund is AI-caused only for the ticket whose reply caused it."""
    caused = set(map(tuple, truth_refunds.loc[truth_refunds["ai_caused"], ["ticket_id", "refund_id"]].values))
    return lambda links: pd.Series([(a, b) in caused for a, b in zip(links["ticket_id"], links["refund_id"])], index=links.index)
