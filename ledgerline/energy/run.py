"""Run the energy invoice check end to end and score it against the answer key.

    python -m ledgerline.energy.generate --seed 42
    python -m ledgerline.energy.run --extractor rules          # offline baseline
    python -m ledgerline.energy.run --extractor llm            # Claude reads the invoices (needs ANTHROPIC_API_KEY)
    python -m ledgerline.energy.run --extractor truth          # perfect reading: tests the checker alone

Writes runs/energy_<extractor>_claims.csv (the dispute list: one line per flagged invoice, with the
£ to claim and why) and appends a row to evals_energy.csv.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .check import check
from .extract import FIELDS, LLMExtractor, RulesExtractor, TruthExtractor, extract_all


def load(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    names = ["sites", "contracts", "meter_reads", "invoices"]
    out = {n: pd.read_csv(d / f"{n}.csv", dtype={"mpan": str}) for n in names}
    if (d / "truth_invoices.csv").exists():
        out["truth"] = pd.read_csv(d / "truth_invoices.csv", dtype={"mpan": str})
    return out


def field_accuracy(extracted: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Share of invoices where each field was read exactly right (numbers to the penny / 0.001p)."""
    t = truth.set_index("invoice_number")
    e = extracted[extracted["extract_error"].isna()].set_index("invoice_id")
    e = e[e.index.isin(t.index)]
    res = {"read_ok": round(len(e) / len(extracted), 3)}
    for f in FIELDS:
        if f == "invoice_number" or f not in e:
            continue
        a, b = e[f], t.loc[e.index, f]
        if f in ("period_start", "period_end"):
            same = pd.to_datetime(a).dt.date == pd.to_datetime(b).dt.date
        elif f in ("mpan", "read_type"):
            same = a.astype(str) == b.astype(str)
        else:
            same = (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).abs() <= 0.011
        res[f] = round(float(same.mean()), 3) if len(e) else 0.0
    return res


def field_misses(extracted: pd.DataFrame, truth: pd.DataFrame, inv: pd.DataFrame, field: str) -> pd.DataFrame:
    """The invoices where one field was read wrong, with what was read and what was printed."""
    e = extracted[extracted["extract_error"].isna()][["invoice_id", field]].rename(columns={field: "read"})
    t = truth[["invoice_number", field]].rename(columns={"invoice_number": "invoice_id", field: "printed"})
    m = e.merge(t, on="invoice_id").merge(inv[["invoice_id", "supplier"]], on="invoice_id")
    if field in ("period_start", "period_end", "mpan", "read_type"):
        bad = m["read"].astype(str) != m["printed"].astype(str)
    else:
        bad = ~((pd.to_numeric(m["read"], errors="coerce") - pd.to_numeric(m["printed"], errors="coerce")).abs() <= 0.011)
    return m[bad]


def score(flags: pd.DataFrame, truth: pd.DataFrame) -> dict:
    m = flags.merge(truth.rename(columns={"invoice_number": "invoice_id", "error_type": "true_type",
                                          "overcharge_gbp": "true_over"})[["invoice_id", "true_type", "true_over"]],
                    on="invoice_id")
    flagged, wrong = m["status"] == "flagged", m["true_type"] != "none"
    tp = int((flagged & wrong).sum())
    return {
        "precision": round(tp / max(int(flagged.sum()), 1), 3),
        "recall": round(tp / max(int(wrong.sum()), 1), 3),
        "type_accuracy": round(float((m.loc[flagged & wrong, "error_type"] == m.loc[flagged & wrong, "true_type"]).mean()), 3) if tp else 0.0,
        "review_share": round(float((m["status"] == "review").mean()), 3),
        "claim_gbp": round(float(m.loc[flagged & (m["overcharge_gbp"] > 0), "overcharge_gbp"].sum()), 2),
        "true_overcharge_gbp": round(float(m["true_over"].sum()), 2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["rules", "llm", "truth"], default="rules")
    ap.add_argument("--data", default="data/energy")
    ap.add_argument("--limit", type=int, default=None, help="only the first N invoices (cheap smoke test)")
    ap.add_argument("--supplier", default=None, help="only this supplier's invoices, e.g. \"Corewell Power\"")
    ap.add_argument("--prompt", default="v2", help="invoice_extract prompt version for the llm reader")
    a = ap.parse_args(argv)

    data = load(a.data)
    inv = data["invoices"]
    if a.supplier:
        inv = inv[inv["supplier"] == a.supplier]
    inv = inv.head(a.limit) if a.limit else inv
    if a.extractor == "llm":
        ex = LLMExtractor(prompt_version=a.prompt)
    else:
        ex = RulesExtractor() if a.extractor == "rules" else TruthExtractor(data["truth"])

    t0 = time.time()
    extracted = extract_all(inv, ex)
    for col in ["extract_error", "mpan", "period_start"]:   # present even if every read failed
        if col not in extracted:
            extracted[col] = None
    failed = extracted["extract_error"].notna()
    if failed.any():
        print(f"\n{int(failed.sum())} of {len(extracted)} invoices could not be read. Most common reasons:")
        print(extracted.loc[failed, "extract_error"].str[:160].value_counts().head(3).to_string())
    if failed.all():
        print("\nNothing was read, so there is nothing to check. Fix the reason above and run again.")
        if a.extractor == "llm":
            print("Tip: check the key with  $env:ANTHROPIC_API_KEY.Substring(0,7)  (should print sk-ant-)")
        return
    flags = check(extracted, data["contracts"], data["meter_reads"])
    secs = round(time.time() - t0, 1)

    sites = data["sites"].set_index("mpan")["name"]
    claims = flags[flags["status"] != "ok"].merge(extracted[["invoice_id", "mpan", "period_start"]], on="invoice_id", how="left")
    claims.insert(1, "site", claims["mpan"].map(sites))
    Path("runs").mkdir(exist_ok=True)
    claims_path = Path("runs") / f"energy_{a.extractor}_claims.csv"
    claims.to_csv(claims_path, index=False)
    extracted.merge(inv[["invoice_id", "supplier"]], on="invoice_id", how="left").to_csv(
        Path("runs") / f"energy_{a.extractor}_extracted.csv", index=False)   # what the reader saw, for audit

    label = f"{ex.model}, prompt {a.prompt}" if a.extractor == "llm" else ex.model
    print(f"\nEnergy invoice check · reader: {ex.name} ({label}) · {len(inv)} invoices"
          + (f" from {a.supplier}" if a.supplier else "") + f" · {secs}s")
    print(flags["status"].value_counts().to_string())
    flagged = flags[flags["status"] == "flagged"]
    if len(flagged):
        print("\nBy error type (£ to claim back):")
        print(flagged.groupby("error_type")["overcharge_gbp"].agg(["count", "sum"]).round(2).to_string())
    print(f"\nTotal to claim back: £{flagged.loc[flagged['overcharge_gbp'] > 0, 'overcharge_gbp'].sum():,.2f}")
    print(f"Dispute list: {claims_path}")

    row = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "extractor": ex.name, "model": ex.model,
           "prompt": a.prompt if a.extractor == "llm" else "", "supplier": a.supplier or "all",
           "invoices": len(inv), "seconds": secs, **ex.usage}
    if "truth" in data:
        truth = data["truth"][data["truth"]["invoice_number"].isin(inv["invoice_id"])]
        s = score(flags, truth)
        print(f"\nAgainst the answer key: precision {s['precision']:.2f} · recall {s['recall']:.2f} · "
              f"error type right {s['type_accuracy']:.0%} · to review {s['review_share']:.0%} · "
              f"found £{s['claim_gbp']:,.2f} of £{s['true_overcharge_gbp']:,.2f}")
        if a.extractor != "truth":
            acc = field_accuracy(extracted, truth)
            worst = sorted(((k, v) for k, v in acc.items() if k != "read_ok"), key=lambda kv: kv[1])[:3]
            print(f"Reading: {acc['read_ok']:.0%} of invoices read; weakest fields: "
                  + ", ".join(f"{k} {v:.0%}" for k, v in worst))
            for field, _ in worst:
                misses = field_misses(extracted, truth, inv, field)
                if len(misses):
                    blank = int(misses["read"].isna().sum())
                    print(f"  {field}: {len(misses)} wrong ({blank} left blank) · by supplier: "
                          + ", ".join(f"{k} {v}" for k, v in misses["supplier"].value_counts().items()))
            row.update({f"field_{k}": v for k, v in acc.items()})
        row.update(s)
    if ex.usage.get("input_tokens"):
        print(f"Tokens: {ex.usage['input_tokens']:,} in / {ex.usage['output_tokens']:,} out")
    log = Path("evals_energy.csv")
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)


if __name__ == "__main__":
    main()
