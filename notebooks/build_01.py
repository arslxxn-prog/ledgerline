"""Builds notebooks/01_reading_building_energy.ipynb. Run: python notebooks/build_01.py"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 01 · Reading a building's energy data

**Goal:** look at a real office's hourly electricity and find three things an energy analyst checks first:
its **schedule**, its **baseload** (what it uses when empty), and how much energy goes **out of hours**. Then put a £ figure on the waste.

**Data:** two London offices from the [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2)
(Miller et al., 2020, CC BY-SA 4.0). Hourly electricity in kWh, 2016–2017. Building names are the dataset's anonymised codes.

**Assumption:** electricity at **£0.25/kWh** for the £ estimates. Change `PRICE` below to try others."""),
code("""import pandas as pd
import matplotlib.pyplot as plt

PRICE = 0.25  # £ per kWh, an assumption
A, B = "Robin_office_Antonina", "Robin_office_Wai"

elec = pd.read_csv("../data/bdg2/london_offices_electricity.csv", parse_dates=["timestamp"], index_col="timestamp")
meta = pd.read_csv("../data/bdg2/london_offices_metadata.csv", index_col="building_id")
meta"""),
md("""## Step 1 · Check the data before trusting it

Same rule as Ledgerline's reading gate: never analyse numbers you haven't checked. Meter data commonly has gaps,
zeros where the meter dropped out, and *flatlines* (the same value repeated for hours, often a stuck reading)."""),
code("""def quality(s):
    flat = s.groupby((s != s.shift()).cumsum()).transform("size") >= 6  # same value 6+ hours running
    return pd.Series({"hours": len(s), "missing %": round(s.isna().mean() * 100, 2),
                      "zero %": round((s == 0).mean() * 100, 2), "flatline %": round(flat[s.notna()].mean() * 100, 2)})

pd.DataFrame({b: quality(elec[b]) for b in [A, B]})"""),
md("""Wai has almost 15% flatline hours. That's a red flag. Where are they?"""),
code("""def flat_mask(s):
    return s.groupby((s != s.shift()).cumsum()).transform("size") >= 6

s = elec[B]
by_month = flat_mask(s).groupby(s.index.to_period("M")).mean().round(2)
print(by_month[by_month > 0])
ax = s.loc["2017-03":"2017-09"].plot(figsize=(11, 3), title="Wai, Mar-Sep 2017: the meter flatlines")
ax.set_ylabel("kWh per hour"); plt.show()"""),
md("""From late April to late August 2017, Wai's readings collapse: mostly about **2 kWh an hour**, with odd fixed blocks
near 55 and only a few normal-looking days, when the building normally uses 120 to 350. A 12-floor office didn't switch
off for a summer: the meter or its data feed broke. If we analysed this as-is, Wai would
look amazingly efficient, and any comparison against it would be wrong.

**Fix:** mark flatline hours as missing, and because the odd "normal" days in a broken stretch can't be trusted either,
drop Wai's whole broken window (20 April to 27 August 2017). Missing data is left out, not counted as real. Everything
below uses `clean`.
(This is the same idea as Ledgerline sending an invoice to a human instead of guessing.)"""),
code("""clean = elec.copy()
for b in [A, B]:
    clean.loc[flat_mask(elec[b]), b] = float("nan")
clean.loc["2017-04-20":"2017-08-27", B] = float("nan")  # Wai's broken meter window
pd.DataFrame({b: quality(clean[b]) for b in [A, B]})"""),
md("""## Step 2 · Look at one week

Before calculating anything, *look*. Questions to answer from the picture:
1. What time does the building wake up and go to sleep?
2. Does the weekend look different?
3. What is the lowest the line ever goes? That floor is the **baseload**."""),
code("""week = clean.loc["2017-03-06":"2017-03-12"]
ax = week.plot(figsize=(11, 4), title="One week in March 2017 (hourly kWh)")
ax.set_ylabel("kWh per hour"); ax.set_xlabel("")
plt.show()"""),
md("""## Step 3 · The average week as a heat map

A heat map of hour of day × day of week shows the schedule at a glance. Dark = high use.
A well-run office shows a clear block from morning to evening on weekdays, and pale nights and weekends."""),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
for ax, b in zip(axes, [A, B]):
    s = clean[b].loc["2017"].dropna()
    grid = s.groupby([s.index.dayofweek, s.index.hour]).mean().unstack(0)
    grid = grid / grid.max().max()  # scale 0-1 so the two buildings compare
    im = ax.imshow(grid, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(7), days); ax.set_title(b); ax.set_xlabel("")
axes[0].set_ylabel("hour of day")
fig.colorbar(im, ax=axes, label="share of peak")
plt.show()"""),
md("""## Step 4 · Baseload and the night-to-day ratio

- **Baseload** = typical use between 01:00 and 05:00, when nobody is in. Servers, fridges, lifts on standby, and anything left on.
- **Occupied load** = average on weekdays 08:00–18:00.
- **Night-to-day ratio** = baseload ÷ occupied load. Lower is better: it means the building really switches off. Compare buildings of a similar type, not against a fixed number."""),
code("""def profile(s):
    h, weekday = s.index.hour, s.index.dayofweek < 5
    occupied = weekday & (h >= 8) & (h < 18)
    base = s[(h >= 1) & (h < 5)].median()
    return pd.Series({
        "kWh in 2017 (hours with data)": round(s.sum()),
        "baseload kWh/h": round(base, 1),
        "occupied kWh/h": round(s[occupied].mean(), 1),
        "night-to-day ratio": round(base / s[occupied].mean(), 2),
        "out-of-hours share of kWh": round(s[~occupied].sum() / s.sum(), 2),
    })

summary = pd.DataFrame({b: profile(clean[b].loc["2017"].dropna()) for b in [A, B]})
summary"""),
md("""## Step 5 · Put a £ figure on it

What if Antonina switched off at night as well as Wai does? Keep its daytime use, but bring its baseload down to
Wai's night-to-day ratio. The hours outside occupancy would drop by the difference. This is an *upper bound* on the
opportunity, not a promise: it counts every out-of-hours kWh above the target floor, including evening wind-down, and some
overnight load (servers, fridges) can't be cut. A real audit would walk the building to find what's left on.

Note how much the data check mattered: with Wai's broken summer left in, its ratio came out at 0.59 and this estimate was
roughly half the size. Bad data didn't just add noise, it changed the answer."""),
code("""s = clean[A].loc["2017"].dropna()
h, weekday = s.index.hour, s.index.dayofweek < 5
occupied = weekday & (h >= 8) & (h < 18)

target_base = summary.loc["night-to-day ratio", B] * summary.loc["occupied kWh/h", A]
excess = (s[~occupied] - target_base).clip(lower=0)   # only the part above the target floor
print(f"Antonina baseload now: {summary.loc['baseload kWh/h', A]} kWh/h, target at Wai's ratio: {target_base:.0f} kWh/h")
print(f"Out-of-hours energy above that floor: {excess.sum():,.0f} kWh a year")
print(f"At £{PRICE}/kWh that is about £{excess.sum() * PRICE:,.0f} a year")"""),
md("""## Your turn

Try these in new cells. Each is a real question an energy analyst would ask.

1. **Christmas shutdown.** Plot 18–31 Dec 2017 for both buildings. Does either one actually drop over the holiday?
2. **Summer vs winter baseload.** Compute the baseload for July and for January. Is there a big difference? Electric heating or cooling running overnight would show up here.
3. **Start-up time.** On weekdays, at what hour does use first rise above `baseload × 1.2`? If plant starts at 05:00 for a 09:00 office, that's an early-start saving.

## What to say in an interview

"I took a year of hourly data for two London offices, checked its quality, caught a meter that had flatlined for a whole summer and excluded it, found one building ran at about two thirds of its daytime load all night,
and sized the opportunity against a peer building at around £X a year." That's schedule, baseload, benchmarking and £ in one sentence."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/01_reading_building_energy.ipynb")
print("written")
