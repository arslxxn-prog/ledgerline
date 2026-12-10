"""Synthetic energy portfolio with known billing errors.

    python -m ledgerline.energy.generate --seed 42      # writes data/energy/*.csv

A multi-site business (24 sites, 12 monthly bills each) on fixed two-rate electricity contracts.
Files written:
  sites.csv           site_id, name, mpan, supplier
  contracts.csv       mpan, day_rate_p, night_rate_p, standing_p_per_day   (what was agreed)
  meter_reads.csv     mpan, period_start, period_end, day_kwh, night_kwh   (what was actually used)
  invoices.csv        invoice_id, mpan, text                                (what the supplier sent)
  truth_invoices.csv  every field of every invoice + error_type + overcharge_gbp  (the engine never reads it)

Errors are injected at known rates so every check can be scored. All rates and names are made up.
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

CCL_P_PER_KWH = 0.801   # Climate Change Levy, synthetic flat rate used across the dataset
VAT_RATE = 0.20         # business supply, standard rate

SUPPLIERS = ["Northgrid Energy", "Brightwatt Supply", "Corewell Power"]
CITIES = ["Birmingham", "Coventry", "Wolverhampton", "Leicester", "Nottingham", "Derby", "Stoke", "Walsall",
          "Solihull", "Worcester", "Telford", "Lichfield", "Redditch", "Tamworth", "Nuneaton", "Rugby",
          "Kidderminster", "Stafford", "Hereford", "Shrewsbury", "Dudley", "Sutton Coldfield", "Bromsgrove", "Burton"]

# error type -> probability per invoice. Rates are kept low and mutually exclusive, like real billing.
ERRORS = {"wrong_rate": 0.05, "estimated_read": 0.06, "standing_days": 0.04, "ccl_rate": 0.03, "duplicate": 0.03}


def month_periods(start: date, n: int):
    d = start
    for _ in range(n):
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        yield d, nxt - timedelta(days=1)
        d = nxt


def money(x: float) -> float:
    return round(x + 1e-9, 2)


def bill(day_kwh, night_kwh, day_rate_p, night_rate_p, standing_p, days, ccl_p=CCL_P_PER_KWH) -> dict:
    """The one formula for an invoice. The checker uses the same arithmetic on the contract values."""
    energy = money((day_kwh * day_rate_p + night_kwh * night_rate_p) / 100)
    standing = money(standing_p * days / 100)
    ccl = money((day_kwh + night_kwh) * ccl_p / 100)
    net = money(energy + standing + ccl)
    vat = money(net * VAT_RATE)
    return {"energy_gbp": energy, "standing_gbp": standing, "ccl_gbp": ccl, "net_gbp": net, "vat_gbp": vat,
            "total_gbp": money(net + vat)}


# ------------------------------------------------------------------ the three supplier layouts
def render(inv: dict, supplier: str) -> str:
    ps, pe = inv["period_start"], inv["period_end"]
    read = "A" if inv["read_type"] == "actual" else "E"
    if supplier == "Northgrid Energy":       # tidy table, rates in p/kWh, ISO-ish dates
        return "\n".join([
            "NORTHGRID ENERGY - Business Electricity Invoice",
            f"Invoice number: {inv['invoice_number']}",
            f"Supply point (MPAN): {inv['mpan']}",
            f"Billing period: {ps:%d/%m/%Y} to {pe:%d/%m/%Y}",
            f"Meter read type: {read}",
            "-" * 52,
            f"Day units      {inv['day_kwh']:>8,} kWh @ {inv['day_rate_p']:.3f} p/kWh   £{inv['energy_day_gbp']:,.2f}",
            f"Night units    {inv['night_kwh']:>8,} kWh @ {inv['night_rate_p']:.3f} p/kWh   £{inv['energy_night_gbp']:,.2f}",
            f"Standing charge {inv['standing_days']} days @ {inv['standing_p']:.2f} p/day      £{inv['standing_gbp']:,.2f}",
            f"Climate Change Levy                         £{inv['ccl_gbp']:,.2f}",
            f"Net amount                                  £{inv['net_gbp']:,.2f}",
            f"VAT @ 20%                                   £{inv['vat_gbp']:,.2f}",
            f"TOTAL DUE                                   £{inv['total_gbp']:,.2f}",
        ])
    if supplier == "Brightwatt Supply":      # prose-ish, rates in £/kWh, long dates
        return "\n".join([
            f"Brightwatt Supply  |  Your bill ref {inv['invoice_number']}",
            f"Hello, here is your electricity bill for meter point {inv['mpan']} covering "
            f"{ps:%d %B %Y} - {pe:%d %B %Y}.",
            f"Reading: {'actual reading' if read == 'A' else 'ESTIMATED reading'}.",
            f"You used {inv['day_kwh']:,} kWh during the day at £{inv['day_rate_p'] / 100:.5f} per kWh "
            f"and {inv['night_kwh']:,} kWh overnight at £{inv['night_rate_p'] / 100:.5f} per kWh.",
            f"Daily charge: £{inv['standing_p'] / 100:.4f} x {inv['standing_days']} days.",
            f"CCL: £{inv['ccl_gbp']:,.2f}. VAT (20%): £{inv['vat_gbp']:,.2f}.",
            f"Amount to pay: £{inv['total_gbp']:,.2f}",
        ])
    # Corewell Power: key-value export, American-ish dates, units in MWh, combined energy line
    return "\n".join([
        "COREWELL POWER LTD :: STATEMENT",
        f"DOC#={inv['invoice_number']}; SUPPLY={inv['mpan']}",
        f"FROM={ps:%Y-%m-%d}; TO={pe:%Y-%m-%d}; DAYS={inv['standing_days']}; READ={'EST' if read == 'E' else 'ACT'}",
        f"CONSUMPTION_MWH: peak={inv['day_kwh'] / 1000:.3f} offpeak={inv['night_kwh'] / 1000:.3f}",
        f"TARIFF: peak {inv['day_rate_p']:.3f}p offpeak {inv['night_rate_p']:.3f}p fixed {inv['standing_p']:.2f}p/d",
        f"CHARGES_GBP: energy={inv['energy_gbp']:.2f} fixed={inv['standing_gbp']:.2f} levy={inv['ccl_gbp']:.2f} "
        f"tax={inv['vat_gbp']:.2f} gross={inv['total_gbp']:.2f}",
    ])


def generate(seed: int = 42, out: str | Path = "data/energy", n_sites: int = 24, n_months: int = 12) -> dict:
    rng = random.Random(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sites, contracts, reads, invoices, truth = [], [], [], [], []
    inv_no = 70000

    for i in range(n_sites):
        mpan = "".join(str(rng.randint(0, 9)) for _ in range(13))
        supplier = SUPPLIERS[i % 3]
        sites.append({"site_id": f"S{i + 1:02d}", "name": f"{CITIES[i]} store", "mpan": mpan, "supplier": supplier})
        c = {"mpan": mpan, "day_rate_p": round(rng.uniform(21, 29), 3), "night_rate_p": round(rng.uniform(13, 18), 3),
             "standing_p_per_day": round(rng.uniform(45, 95), 2)}
        contracts.append(c)
        base = rng.uniform(6000, 22000)   # monthly kWh scale for this site

        for ps, pe in month_periods(date(2025, 12, 1), n_months):
            days = (pe - ps).days + 1
            winter = 1.25 if ps.month in (12, 1, 2) else 0.9 if ps.month in (6, 7, 8) else 1.0
            total = base * winter * rng.uniform(0.9, 1.1)
            day_kwh, night_kwh = round(total * 0.72), round(total * 0.28)
            reads.append({"mpan": mpan, "period_start": ps, "period_end": pe, "day_kwh": day_kwh, "night_kwh": night_kwh})

            # start from the correct bill, then maybe break it
            f = dict(day_kwh=day_kwh, night_kwh=night_kwh, day_rate_p=c["day_rate_p"], night_rate_p=c["night_rate_p"],
                     standing_p=c["standing_p_per_day"], standing_days=days, ccl_p=CCL_P_PER_KWH, read_type="actual")
            roll, err, acc = rng.random(), "none", 0.0
            for name, p in ERRORS.items():
                acc += p
                if roll < acc:
                    err = name
                    break
            if err == "wrong_rate":
                f["day_rate_p"] = round(c["day_rate_p"] * rng.uniform(1.08, 1.2), 3)
            elif err == "estimated_read":
                k = rng.uniform(1.15, 1.4)
                f["day_kwh"], f["night_kwh"], f["read_type"] = round(day_kwh * k), round(night_kwh * k), "estimated"
            elif err == "standing_days":
                f["standing_days"] = days + rng.randint(3, 10)
            elif err == "ccl_rate":
                f["ccl_p"] = round(CCL_P_PER_KWH * rng.uniform(1.4, 2.0), 3)

            correct = bill(day_kwh, night_kwh, c["day_rate_p"], c["night_rate_p"], c["standing_p_per_day"], days)
            b = bill(f["day_kwh"], f["night_kwh"], f["day_rate_p"], f["night_rate_p"], f["standing_p"],
                     f["standing_days"], f["ccl_p"])
            copies = 2 if err == "duplicate" else 1
            for copy in range(copies):
                inv_no += rng.randint(1, 9)
                inv = {"invoice_number": f"INV-{inv_no}", "mpan": mpan, "period_start": ps, "period_end": pe, **f, **b,
                       "energy_day_gbp": money(f["day_kwh"] * f["day_rate_p"] / 100),
                       "energy_night_gbp": money(f["night_kwh"] * f["night_rate_p"] / 100)}
                is_dup = copy == 1
                e = "duplicate" if is_dup else ("none" if err == "duplicate" else err)
                over = b["total_gbp"] if is_dup else money(b["total_gbp"] - correct["total_gbp"])
                invoices.append({"invoice_id": inv["invoice_number"], "mpan": mpan, "supplier": supplier,
                                 "text": render(inv, supplier)})
                truth.append({**{k: inv[k] for k in ["invoice_number", "mpan", "period_start", "period_end", "day_kwh",
                                                     "night_kwh", "day_rate_p", "night_rate_p", "standing_p",
                                                     "standing_days", "ccl_gbp", "vat_gbp", "total_gbp", "read_type"]},
                              "supplier": supplier, "error_type": e, "overcharge_gbp": over})

    frames = {"sites": pd.DataFrame(sites), "contracts": pd.DataFrame(contracts), "meter_reads": pd.DataFrame(reads),
              "invoices": pd.DataFrame(invoices), "truth_invoices": pd.DataFrame(truth)}
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False)
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/energy")
    a = ap.parse_args()
    f = generate(a.seed, a.out)
    t = f["truth_invoices"]
    print(f"{len(f['sites'])} sites, {len(t)} invoices written to {a.out}/")
    print(t["error_type"].value_counts().to_string())
    print(f"True overcharge: £{t['overcharge_gbp'].sum():,.2f}")
