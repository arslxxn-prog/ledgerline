"""Run the week-1 pipeline and compare three views of the same month:

  vendor  : what the AI vendor's dashboard implies (every billed resolution counts)
  naive   : every repeat contact and every post-close refund counts against the AI
  truth   : ground truth from the generator (the target the LLM judges must approach)

Also scores the naive flags against truth, so week 2 has a baseline to beat.

Run:  python -m ledgerline.run --data data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .match import build_evidence
from .metrics import naive_refund, naive_repeat, oracle_refund, oracle_repeat, reconcile


def precision_recall(pred: pd.Series, true: pd.Series) -> tuple[float, float]:
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    return (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--minutes", type=float, default=9, help="agent minutes per rework ticket")
    ap.add_argument("--rate", type=float, default=22, help="hourly agent cost, GBP")
    a = ap.parse_args()
    d = Path(a.data)

    tickets = pd.read_csv(d / "tickets.csv", dtype={"order_number": str})
    refunds = pd.read_csv(d / "refunds.csv")
    invoice = pd.read_csv(d / "invoice.csv").iloc[0]
    truth = pd.read_csv(d / "truth.csv")
    truth_pairs = pd.read_csv(d / "truth_pairs.csv")
    truth_refunds = pd.read_csv(d / "truth_refunds.csv")

    ev = build_evidence(tickets, refunds)
    common = dict(invoice_total=float(invoice["total"]), billed_resolutions=int(invoice["ai_resolutions_billed"]),
                  minutes_per_rework=a.minutes, hourly_agent_cost=a.rate)
    naive, naive_t = reconcile(ev.ai_tickets, ev.repeat_pairs, ev.refund_links, naive_repeat, naive_refund, **common)
    oracle, oracle_t = reconcile(ev.ai_tickets, ev.repeat_pairs, ev.refund_links,
                                 oracle_repeat(truth_pairs), oracle_refund(truth_refunds), **common)

    print(f"Evidence: {len(ev.ai_tickets)} AI-closed tickets | {len(ev.repeat_pairs)} repeat-contact candidates | "
          f"{len(ev.refund_links)} refund links | {len(ev.no_order_link)} with no order link\n")
    rows = [
        ("Counted as completed", f"{int(invoice['ai_resolutions_billed']):,}", f"{naive.genuinely_completed:,}", f"{oracle.genuinely_completed:,}"),
        ("False resolution rate", "0.0%", f"{naive.false_resolution_rate:.1%}", f"{oracle.false_resolution_rate:.1%}"),
        ("Rework labour (GBP)", "0", f"{naive.rework_labour_gbp:,.0f}", f"{oracle.rework_labour_gbp:,.0f}"),
        ("Refund exposure (GBP)", "0", f"{naive.refund_exposure_gbp:,.0f}", f"{oracle.refund_exposure_gbp:,.0f}"),
        ("Cost per completed issue", f"£{naive.vendor_cost_per_resolution_gbp:.2f}",
         f"£{naive.true_cost_per_completed_gbp:.2f}", f"£{oracle.true_cost_per_completed_gbp:.2f}"),
    ]
    print(f"{'':28s}{'vendor':>12s}{'naive':>12s}{'truth':>12s}")
    for r in rows:
        print(f"{r[0]:28s}{r[1]:>12s}{r[2]:>12s}{r[3]:>12s}")

    # Score naive flags against ground truth (the generator's labels)
    gold = truth.set_index("ticket_id")["true_label"].eq("false_resolution")
    pred = naive_t.set_index("ticket_id")["false_resolution"].reindex(gold.index).fillna(False)
    p, r = precision_recall(pred, gold)
    o_pred = oracle_t.set_index("ticket_id")["false_resolution"].reindex(gold.index).fillna(False)
    op, orr = precision_recall(o_pred, gold)
    print(f"\nFalse-resolution flags vs ground truth:")
    print(f"  naive : precision {p:.2f}  recall {r:.2f}   <- week 2 LLM judges must beat this")
    print(f"  oracle: precision {op:.2f}  recall {orr:.2f}   <- sanity check on matching (should be ~1.00)")
    misses = gold[gold & ~o_pred].index.tolist()
    if misses:
        print(f"  oracle misses {len(misses)} tickets (matching gaps to investigate): {misses[:5]}")


if __name__ == "__main__":
    main()
