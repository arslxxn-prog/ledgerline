"""Checking invoices: what should this bill have been, and where does it differ?

For every extracted invoice, in this order:
  1. Reading gate   - do the invoice's own numbers add up (energy, VAT, total)? If not, the read is
                      suspect, so the invoice goes to a person instead of being judged on bad numbers.
  2. Duplicate      - a second bill for the same supply point and period is overcharged in full.
  3. Expected bill  - recomputed from the contract rates and the metered kWh for that period.
  4. Breakdown      - the difference is split into causes, each in £ including VAT:
                        rate      billed unit rate above the contract rate
                        volume    billed kWh above the metered kWh (usually an estimated read)
                        standing  wrong standing-charge rate or number of days
                        ccl       levy charged above the statutory rate
                      The largest cause names the error.
Everything here is plain arithmetic, so every flag can be explained line by line.
"""
from __future__ import annotations

import pandas as pd

from .generate import CCL_P_PER_KWH, VAT_RATE, bill

TOLERANCE_GBP = 1.00          # ignore pennies of rounding
ARITH_TOLERANCE_GBP = 0.10    # the reading gate's allowance for supplier rounding

CAUSE_TO_ERROR = {"rate": "wrong_rate", "volume": "estimated_read", "standing": "standing_days", "ccl": "ccl_rate"}


def _adds_up(r) -> tuple[bool, str]:
    """Check the invoice against itself, using only numbers printed on it."""
    energy = (r.day_kwh * r.day_rate_p + r.night_kwh * r.night_rate_p) / 100
    standing = r.standing_p * r.standing_days / 100
    ccl = r.ccl_gbp if pd.notna(r.ccl_gbp) else (r.day_kwh + r.night_kwh) * CCL_P_PER_KWH / 100
    net = energy + standing + ccl
    vat = r.vat_gbp if pd.notna(r.vat_gbp) else net * VAT_RATE
    problems = []
    if abs(net * VAT_RATE - vat) > ARITH_TOLERANCE_GBP:
        problems.append(f"VAT £{vat:,.2f} is not 20% of £{net:,.2f}")
    if abs(net + vat - r.total_gbp) > ARITH_TOLERANCE_GBP:
        problems.append(f"lines add to £{net + vat:,.2f} but total says £{r.total_gbp:,.2f}")
    return not problems, "; ".join(problems)


def check(extracted: pd.DataFrame, contracts: pd.DataFrame, reads: pd.DataFrame) -> pd.DataFrame:
    """One row per invoice: status ok / flagged / review, the error, the £ to claim back and why."""
    con = contracts.set_index("mpan")
    rd = reads.assign(period_start=pd.to_datetime(reads["period_start"]).dt.date).set_index(["mpan", "period_start"])
    seen: dict[tuple, str] = {}
    out = []

    for r in extracted.itertuples():
        row = {"invoice_id": r.invoice_id, "status": "ok", "error_type": "none", "overcharge_gbp": 0.0, "why": ""}
        err = getattr(r, "extract_error", None)
        if isinstance(err, str) and err:   # pandas stores "no error" as NaN, which is truthy
            out.append({**row, "status": "review", "error_type": "unreadable", "why": err})
            continue
        mpan, ps = str(r.mpan), pd.to_datetime(r.period_start).date()
        ok, problem = _adds_up(r)
        if not ok:
            out.append({**row, "status": "review", "error_type": "doesnt_add_up", "why": problem})
            continue
        if mpan not in con.index or (mpan, ps) not in rd.index:
            out.append({**row, "status": "review", "error_type": "no_match",
                        "why": f"no contract or meter read for MPAN {mpan}, period starting {ps}"})
            continue
        if (mpan, ps) in seen:
            out.append({**row, "status": "flagged", "error_type": "duplicate", "overcharge_gbp": round(r.total_gbp, 2),
                        "why": f"same supply point and period already billed on {seen[(mpan, ps)]}"})
            continue
        seen[(mpan, ps)] = r.invoice_id

        c, m = con.loc[mpan], rd.loc[(mpan, ps)]
        days = (pd.to_datetime(r.period_end) - pd.to_datetime(r.period_start)).days + 1
        expected = bill(m.day_kwh, m.night_kwh, c.day_rate_p, c.night_rate_p, c.standing_p_per_day, days)
        billed_kwh, metered_kwh = r.day_kwh + r.night_kwh, m.day_kwh + m.night_kwh
        gross = 1 + VAT_RATE
        causes = {
            "rate": ((r.day_rate_p - c.day_rate_p) * r.day_kwh + (r.night_rate_p - c.night_rate_p) * r.night_kwh) / 100 * gross,
            "volume": (((r.day_kwh - m.day_kwh) * c.day_rate_p + (r.night_kwh - m.night_kwh) * c.night_rate_p) / 100
                       + (billed_kwh - metered_kwh) * CCL_P_PER_KWH / 100) * gross,
            "standing": (r.standing_p * r.standing_days - c.standing_p_per_day * days) / 100 * gross,
            "ccl": ((r.ccl_gbp if pd.notna(r.ccl_gbp) else 0) - billed_kwh * CCL_P_PER_KWH / 100) * gross,
        }
        over = round(r.total_gbp - expected["total_gbp"], 2)
        if over > TOLERANCE_GBP:
            main = max(causes, key=causes.get)
            parts = [f"{k} £{v:,.2f}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1]) if v > TOLERANCE_GBP]
            note = {
                "rate": f"day rate {r.day_rate_p:.3f}p vs contract {c.day_rate_p:.3f}p",
                "volume": f"billed {billed_kwh:,.0f} kWh vs metered {metered_kwh:,.0f} kWh"
                          + (" (estimated read)" if r.read_type == "estimated" else ""),
                "standing": f"{r.standing_days} days at {r.standing_p:.2f}p vs {days} days at {c.standing_p_per_day:.2f}p",
                "ccl": f"levy £{r.ccl_gbp:,.2f} vs £{billed_kwh * CCL_P_PER_KWH / 100:,.2f} at the statutory rate",
            }[main]
            row.update(status="flagged", error_type=CAUSE_TO_ERROR[main], overcharge_gbp=over,
                       why=f"billed £{r.total_gbp:,.2f}, expected £{expected['total_gbp']:,.2f}: {note}. Causes: {', '.join(parts)}")
        elif over < -TOLERANCE_GBP:
            row.update(status="flagged", error_type="undercharge", overcharge_gbp=over,
                       why=f"billed £{r.total_gbp:,.2f}, expected £{expected['total_gbp']:,.2f}: undercharged, may be back-billed")
        out.append(row)
    return pd.DataFrame(out)
