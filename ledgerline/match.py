"""Deterministic matching: no LLM in this file.

Turns the three exports into candidate evidence for each AI-closed ticket:
  - repeat contacts by the same customer within the window after the AI close
  - human rework flags
  - refunds on the customer's order within the window after the AI close
Every link records the rule that produced it, so a reviewer can see why.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import pandas as pd

WINDOW_DAYS = 7


def normalise_email(email: str) -> str:
    """Lowercase, trim, and drop +tags: 'Sam.Smith+support@X.com ' -> 'sam.smith@x.com'."""
    if not isinstance(email, str) or "@" not in email:
        return ""
    user, dom = email.strip().lower().split("@", 1)
    return f"{re.sub(r'\+.*$', '', user)}@{dom}"


def parse_ts(s: pd.Series) -> pd.Series:
    """Accepts naive 'YYYY-MM-DD HH:MM:SS' and ISO '...Z'; returns naive UTC timestamps."""
    return pd.to_datetime(s, utc=True, format="mixed").dt.tz_localize(None)


@dataclass
class Evidence:
    ai_tickets: pd.DataFrame      # one row per AI-closed ticket, with customer_key and rework flag
    repeat_pairs: pd.DataFrame    # ticket_id, followup_ticket_id, hours_after_close, match_rule
    refund_links: pd.DataFrame    # ticket_id, refund_id, amount_gbp, partial, reason, match_rule
    no_order_link: pd.DataFrame   # AI tickets with no order number and no known customer: cannot carry refund evidence


def assign_customer_keys(tickets: pd.DataFrame, refunds: pd.DataFrame) -> pd.DataFrame:
    """customer_key = normalised email; tickets from an unknown email are folded onto a known
    customer when the name matches exactly one known key (alias emails)."""
    t = tickets.copy()
    t["email_norm"] = t["customer_email"].map(normalise_email)
    known = set(refunds["customer_email"].map(normalise_email))
    # emails seen on tickets that also carry an order number are trustworthy anchors too
    known |= set(t.loc[t["order_number"].fillna("") != "", "email_norm"])
    name_to_keys = (t[t["email_norm"].isin(known)].groupby("customer_name")["email_norm"]
                    .agg(lambda s: sorted(set(s))).to_dict())

    def key(row):
        if row.email_norm in known:
            return row.email_norm, "email"
        keys = name_to_keys.get(row.customer_name, [])
        if len(keys) == 1:
            return keys[0], "name"
        return row.email_norm, "email_unanchored"

    t[["customer_key", "key_rule"]] = t.apply(lambda r: pd.Series(key(r)), axis=1)
    return t


def build_evidence(tickets: pd.DataFrame, refunds: pd.DataFrame, window_days: int = WINDOW_DAYS) -> Evidence:
    t = assign_customer_keys(tickets, refunds)
    t["created_at"] = parse_ts(t["created_at"])
    t["closed_at"] = parse_ts(t["closed_at"])
    t["order_number"] = t["order_number"].fillna("").astype(str)
    t["rework"] = t["reopened"].astype(bool) | t["reassigned_to_human"].astype(bool)

    r = refunds.copy()
    r["created_at"] = parse_ts(r["created_at"])
    r["customer_key"] = r["customer_email"].map(normalise_email)

    ai = t[t["closed_by"] == "ai_agent"].copy()

    con = duckdb.connect()
    con.register("t", t)
    con.register("ai", ai)
    con.register("r", r)

    repeat_pairs = con.execute(f"""
        SELECT ai.ticket_id, t.ticket_id AS followup_ticket_id,
               date_diff('minute', ai.closed_at, t.created_at) / 60.0 AS hours_after_close,
               CASE WHEN t.customer_key = ai.customer_key THEN t.key_rule ELSE 'order_number' END AS match_rule
        FROM ai JOIN t ON t.ticket_id <> ai.ticket_id AND (
              t.customer_key = ai.customer_key
           OR (ai.order_number <> '' AND t.order_number = ai.order_number))
        WHERE t.created_at > ai.closed_at
          AND t.created_at <= ai.closed_at + INTERVAL {int(window_days)} DAY
        ORDER BY ai.ticket_id, t.created_at
    """).df()

    # Refunds: by order number when the ticket has one, otherwise any order of the same customer.
    refund_links = con.execute(f"""
        SELECT ai.ticket_id, r.refund_id, r.amount_gbp, r.partial, r.reason,
               CASE WHEN ai.order_number <> '' THEN 'order_number' ELSE 'customer_key' END AS match_rule
        FROM ai JOIN r ON (
              (ai.order_number <> '' AND r.order_number = ai.order_number)
           OR (ai.order_number = '' AND r.customer_key = ai.customer_key))
        WHERE r.created_at > ai.closed_at
          AND r.created_at <= ai.closed_at + INTERVAL {int(window_days)} DAY
        ORDER BY ai.ticket_id
    """).df()

    no_order_link = ai[(ai["order_number"] == "") & (ai["key_rule"] == "email_unanchored")]
    return Evidence(ai, repeat_pairs, refund_links, no_order_link)
