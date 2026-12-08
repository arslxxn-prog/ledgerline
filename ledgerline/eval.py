"""Evaluation harness: run a judge end to end and score it against ground truth.

Every run appends one row to evals.csv, so prompt versions, models and thresholds can be
compared side by side.

  python -m ledgerline.eval --judge rules                     # offline, no API key
  python -m ledgerline.eval --judge llm --limit 80            # quick, cheap smoke test
  python -m ledgerline.eval --judge llm                       # full run (cached after the first time)
  python -m ledgerline.eval --judge llm --prompt-version v2   # compare a new prompt
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .audit import AuditLog
from .judging import counted, judge_refunds, judge_repeats
from .llm import LLMJudge, RulesJudge
from .match import build_evidence
from .metrics import naive_refund, naive_repeat, oracle_refund, oracle_repeat, reconcile
from .retrieval import load_sections


def pr(pred: pd.Series, true: pd.Series) -> tuple[float, float]:
    pred, true = pred.astype(bool), true.astype(bool)
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    return (tp / (tp + fp) if tp + fp else float("nan")), (tp / (tp + fn) if tp + fn else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--judge", choices=["rules", "llm"], default="rules")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="confidence needed to count a decision; 0.6 chosen from the threshold experiment (see README)")
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N candidates of each kind")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--price-in", type=float, default=None, help="USD per million input tokens, for the cost line")
    ap.add_argument("--price-out", type=float, default=None, help="USD per million output tokens")
    a = ap.parse_args()
    d = Path(a.data)
    t0 = time.time()

    tickets = pd.read_csv(d / "tickets.csv", dtype={"order_number": str})
    refunds = pd.read_csv(d / "refunds.csv")
    invoice = pd.read_csv(d / "invoice.csv").iloc[0]
    truth = pd.read_csv(d / "truth.csv")
    tpairs = pd.read_csv(d / "truth_pairs.csv")
    trefunds = pd.read_csv(d / "truth_refunds.csv")
    sections = load_sections(d / "policy.md")

    ev = build_evidence(tickets, refunds)
    pairs, links = ev.repeat_pairs, ev.refund_links
    if a.limit:
        pairs, links = pairs.head(a.limit), links.head(a.limit)

    judge = RulesJudge() if a.judge == "rules" else LLMJudge(model=a.model, prompt_version=a.prompt_version)
    audit = AuditLog("runs/audit.sqlite")
    rj = judge_repeats(pairs, tickets, judge, audit, a.threshold, a.workers)
    closed = ev.ai_tickets.set_index("ticket_id")["closed_at"]
    fj = judge_refunds(links, tickets, refunds, closed, sections, judge, audit, a.threshold, a.workers)

    # --- classifier scores (on every decision the judge made, whatever its route)
    same_truth = set(map(tuple, tpairs.loc[tpairs["same_issue"], ["ticket_id", "followup_ticket_id"]].values))
    rj["truth"] = [(x, y) in same_truth for x, y in zip(rj.ticket_id, rj.followup_ticket_id)]
    ok = rj["route"] != "error"
    rp, rr = pr(rj.loc[ok, "same_issue"], rj.loc[ok, "truth"])
    caused_truth = set(map(tuple, trefunds.loc[trefunds["ai_caused"], ["ticket_id", "refund_id"]].values))
    fj["truth"] = [(x, y) in caused_truth for x, y in zip(fj.ticket_id, fj.refund_id)]
    okf = fj["route"] != "error"
    fp_, fr_ = pr(fj.loc[okf, "ai_caused"], fj.loc[okf, "truth"])

    # --- end-to-end: the report the CFO would see vs ground truth
    common = dict(invoice_total=float(invoice["total"]), billed_resolutions=int(invoice["ai_resolutions_billed"]))
    engine, _ = reconcile(ev.ai_tickets, rj, fj, counted(rj, "same_issue"), counted(fj, "ai_caused"), **common)
    naive, _ = reconcile(ev.ai_tickets, pairs, links, naive_repeat, naive_refund, **common)
    oracle, _ = reconcile(ev.ai_tickets, pairs, links, oracle_repeat(tpairs), oracle_refund(trefunds), **common)

    decisions = len(rj) + len(fj)
    review = int((rj.route == "review").sum() + (fj.route == "review").sum())
    errors = int((rj.route == "error").sum() + (fj.route == "error").sum())
    usage = judge.usage
    cost = (usage["input_tokens"] * a.price_in + usage["output_tokens"] * a.price_out) / 1e6 \
        if a.price_in is not None and a.price_out is not None else None
    secs = time.time() - t0

    print(f"Judge: {judge.name} ({judge.model}, prompt {getattr(judge, 'prompt_version', '-')}), threshold {a.threshold}"
          f"{f', limit {a.limit}' if a.limit else ''}\n")
    print(f"{'Classifier':34s}{'precision':>10s}{'recall':>9s}")
    print(f"{'Repeat contact: same issue?':34s}{rp:>10.2f}{rr:>9.2f}   ({len(rj)} pairs)")
    print(f"{'Refund: caused by AI error?':34s}{fp_:>10.2f}{fr_:>9.2f}   ({len(fj)} refund links)")
    print(f"\n{'Report':34s}{'naive':>10s}{'engine':>10s}{'truth':>10s}")
    print(f"{'False resolution rate':34s}{naive.false_resolution_rate:>10.1%}{engine.false_resolution_rate:>10.1%}"
          f"{oracle.false_resolution_rate:>10.1%}")
    print(f"{'Refund exposure (GBP)':34s}{naive.refund_exposure_gbp:>10,.0f}{engine.refund_exposure_gbp:>10,.0f}"
          f"{oracle.refund_exposure_gbp:>10,.0f}")
    print(f"{'Cost per completed issue (GBP)':34s}{naive.true_cost_per_completed_gbp:>10.2f}"
          f"{engine.true_cost_per_completed_gbp:>10.2f}{oracle.true_cost_per_completed_gbp:>10.2f}")
    print(f"\nRouted to human review: {review}/{decisions} ({review / max(decisions, 1):.0%}) | errors quarantined: {errors}")
    print(f"Tokens: {usage['input_tokens']:,} in / {usage['output_tokens']:,} out"
          f"{f' | est. cost ${cost:.2f}' if cost is not None else ''} | {secs:.0f}s | audit run {audit.run_id}")
    if a.limit:
        print("Note: --limit judges a subset, so the report rows understate failures; use the classifier scores.")

    row = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "judge": judge.name,
           "model": judge.model, "prompt_version": getattr(judge, "prompt_version", "-"), "threshold": a.threshold,
           "limit": a.limit, "repeat_precision": round(rp, 3), "repeat_recall": round(rr, 3),
           "policy_precision": round(fp_, 3), "policy_recall": round(fr_, 3),
           "fr_rate_engine": round(engine.false_resolution_rate, 4), "fr_rate_truth": round(oracle.false_resolution_rate, 4),
           "fr_error_pp": round(100 * (engine.false_resolution_rate - oracle.false_resolution_rate), 2),
           "review_share": round(review / max(decisions, 1), 3), "errors": errors,
           "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
           "cost_usd": round(cost, 4) if cost is not None else "", "seconds": round(secs, 1), "audit_run": audit.run_id}
    path = Path("evals.csv"); new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
    Path("runs").mkdir(exist_ok=True)
    rj[~rj.truth.eq(rj.same_issue.fillna(False).astype(bool))].to_csv(f"runs/{audit.run_id}_repeat_errors.csv", index=False)
    fj[~fj.truth.eq(fj.ai_caused.fillna(False).astype(bool))].to_csv(f"runs/{audit.run_id}_policy_errors.csv", index=False)
    print(f"Wrong calls saved to runs/{audit.run_id}_*_errors.csv for the failure log.")


if __name__ == "__main__":
    main()
