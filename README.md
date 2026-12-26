# Ledgerline

An internal AI workflow that checks whether AI customer service is really worth what it costs.

AI support vendors bill per "resolution", but their dashboards count a ticket as resolved even when the customer comes back days later, a human has to redo the work, or a refund follows. Ledgerline reconciles three exports (helpdesk tickets, Shopify refunds, AI vendor invoice) into one number a manager can defend: **true cost per genuinely completed issue**.

> All data in this repo is synthetic, generated with known ground truth so every step can be measured.

## Status: week 3 in progress (human review)

| Done | Next |
| --- | --- |
| Synthetic month with ground truth, matcher, formulas, baselines | One-page PDF report |
| Repeat-contact classifier and policy checker (rules and Claude) | MCP server over the data (stretch) |
| Policy retrieval, confidence routing, error quarantine, audit log | |
| Evaluation harness, 40 hard cases, threshold experiment | |
| Review-queue UI (Streamlit) with human overrides | |
| **Workflow 2: energy invoice checking (rules and Claude readers), 35 tests** | |

## Results (seed 42, Claude Haiku, threshold 0.6)

|                          | Vendor dashboard | Naive count | Ledgerline (Claude) | Ground truth |
| ------------------------ | ---------------: | ----------: | ------------------: | -----------: |
| Counted as completed     | 1,700 | 1,154 | 1,376 | 1,376 |
| False resolution rate    | 0% | 32.1% | **19.1%** | 19.1% |
| Refund exposure          | £0 | £9,743 | **£3,575** | £3,575 |
| Cost per completed issue | £0.85 | £1.55 | **£1.30** | £1.30 |

The vendor's dashboard understates the real cost by about 35%. Counting every follow-up and refund as a failure overstates it, with flags that are right only 59% of the time. The engine matches the ground truth on all three numbers.

**Judges compared**

| Judge | Hard cases (40) | Repeat precision / recall | Policy precision / recall |
| --- | ---: | ---: | ---: |
| Naive (count everything) | n/a | 0.59 / 1.00 (end to end) | n/a |
| Keyword rules | 50% | 1.00 / 0.79 | 1.00 / 1.00 |
| Claude Haiku, prompt v1 | **98%** | **1.00 / 1.00** | 0.96 / 1.00 |

The rules look strong on the synthetic month because it is generated from templates a regex can learn. On 40 hand-written cases with negation, implied time windows and polite openers they score 50%; Claude scores 98%. The few wrong policy calls were low-confidence and went to review, so none reached the report.

**Choosing the confidence threshold** (free to test: every answer is cached)

| Threshold | Sent to human review | Engine vs truth |
| ---: | ---: | ---: |
| 0.7 | 17% | 19.1% vs 19.1% |
| **0.6** | **7%** | 19.1% vs 19.1% |
| 0.5 | 7% | 19.1% vs 19.1% |

0.6 cuts human review by more than half with no loss of accuracy; 0.5 saves one more review, so it is not worth the extra risk.

**Cost:** about 1,150 input and 170 output tokens per decision. At about 260 decisions per 1,000 AI-closed tickets, that is roughly 300k input and 44k output tokens per 1,000 tickets. Answers are cached, so re-running an evaluation costs nothing.

**What went wrong along the way:** see [FAILURE_LOG.md](FAILURE_LOG.md). The biggest lesson was that low precision came from mislabelled ground truth, not the model: fixing the data took repeat precision from 0.76 to 1.00 without touching the prompt.

## Workflow 2: energy invoice checking

The same core idea applied to a different back office. A business with 24 sites receives 12 monthly electricity bills per site from three suppliers, each with its own invoice layout (a table, a letter with rates in £/kWh, a machine export in MWh). Suppliers make mistakes: wrong unit rate, estimated reads far above the meter, wrong standing-charge days, the levy charged at the wrong rate, and duplicate bills.

- **Reading (the LLM's job):** Claude turns each invoice into a validated `InvoiceFields` record in fixed units. A regex reader is the baseline: exact on the layouts someone wrote patterns for, and it refuses the rest rather than guessing.
- **Checking (code's job):** a reading gate first confirms the invoice adds up on its own numbers (otherwise it goes to review). Then the bill is recomputed from the contract rates and metered kWh, and the difference is split into causes (rate, volume, standing charge, levy) in £ including VAT. Duplicates are charged in full.
- **Output:** `runs/energy_<reader>_claims.csv`, a dispute list with the site, the £ to claim back and a one-line reason (e.g. *"day rate 25.890p vs contract 23.160p"*).

| Reader (seed 42, 294 invoices, £46,459 truly overcharged) | Precision | Recall | Sent to review | £ found |
| --- | --- | --- | --- | --- |
| Perfect reading (answer key): tests the checker alone | 1.00 | 1.00 | 0% | £46,459 |
| Regex rules | 1.00 | 0.66 | 34% (the unfamiliar layout) | £26,850 |
| **Claude Haiku** (all three layouts, 57 s, ~460k in / 110k out tokens) | **1.00** | **1.00** | **0%** | **£46,459** |

Claude closed the whole gap the regex reader left: same precision, every overcharge found, nothing left for a person to read. With prompt v1, the levy and VAT were left blank on a quarter of one supplier's invoices (it labels them `levy=` and `tax=`). The results were still right, because the checker recomputes every bill, but a one-line fix in prompt v2 took both fields to 100% (failure log #7).

```bash
python -m ledgerline.energy.generate --seed 42
python -m ledgerline.energy.run --extractor rules
python -m ledgerline.energy.run --extractor llm --limit 30   # cheap smoke test
python -m ledgerline.energy.run --extractor llm
```

## Learning notebooks: building energy data

Notebooks that build up the building-energy side of the domain (HVAC, BMS, metering) on real data.

- [`notebooks/01_reading_building_energy.ipynb`](notebooks/01_reading_building_energy.ipynb): a year of hourly electricity for two London offices. Checks data quality (one meter flatlined for a whole summer and is excluded), reads the schedule from a heat map, measures baseload and the night-to-day ratio, and sizes the out-of-hours opportunity against a peer building.

Data: [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2), Miller et al. 2020, CC BY-SA 4.0 (the two-building extract in `data/bdg2/` is shared under the same licence). Run with `pip install notebook matplotlib`, then `jupyter notebook notebooks/`.

## Run it

```bash
pip install -r requirements.txt
python -m ledgerline.generate --seed 42      # writes data/*.csv
python -m ledgerline.run                     # week 1: vendor vs naive vs truth
python -m ledgerline.eval --judge rules      # week 2, offline: full pipeline with the rules judge
python -m ledgerline.hard_eval --judge rules # 40 hard cases built to break keyword rules
pytest -q
```

With an Anthropic API key (export `ANTHROPIC_API_KEY`, see `.env.example`):

```bash
python -m ledgerline.hard_eval --judge llm          # 40 calls: the fair rules-vs-LLM comparison
python -m ledgerline.eval --judge llm --limit 80    # cheap smoke test of the full pipeline
python -m ledgerline.eval --judge llm               # full month; answers are cached, reruns are free
```

Then review the calls the model wasn't sure about:

```bash
streamlit run app.py
```

The queue shows the least confident calls first, with both conversations side by side and the model's answer, confidence and reason. Each decision is stored as a new row in the audit log's `overrides` table, next to the model's original verdict (which is never edited). The report at the bottom shows the numbers **before review**, **after review**, and against the **answer key** (synthetic data only).

Each `eval` run appends a row to `evals.csv` (scores, review share, tokens, time) and saves its wrong calls to `runs/` for the failure log.

## Layout

```
ledgerline/generate.py   synthetic data + ground truth (the engine never reads truth*.csv)
ledgerline/match.py      deterministic matching in DuckDB: repeat contacts, rework, refunds
ledgerline/metrics.py    formulas, drill-down table, baseline and oracle judges
ledgerline/run.py        week-1 pipeline and scoring
ledgerline/schemas.py    Pydantic verdicts every judge must return
ledgerline/prompts/      versioned prompts (repeat_v1.md, policy_v1.md)
ledgerline/llm.py        RulesJudge and LLMJudge (forced tool call, validation retry, disk cache)
ledgerline/retrieval.py  picks the relevant policy section for the policy checker
ledgerline/judging.py    runs a judge over the evidence, routes by confidence, quarantines errors
ledgerline/audit.py      append-only SQLite log of every decision
ledgerline/review.py     review queue logic: pending items, human overrides, report before/after review
app.py                   Streamlit review screen (a thin layer over review.py)
ledgerline/energy/       workflow 2: generate.py (portfolio + invoices + answer key), extract.py (rules / Claude readers),
                         check.py (reading gate, expected bill, cause breakdown), run.py (dispute list + scores)
ledgerline/eval.py       end-to-end evaluation against ground truth, appends to evals.csv
ledgerline/hard_eval.py  scores a judge on data/hard_cases.csv
FAILURE_LOG.md           every wrong result, its cause, fix and lesson
data/policy.md           the brand policy the week-2 policy checker will retrieve from
tests/                   window edges, refund timing, alias emails, formulas, routing, audit, LLM parsing with a fake client
```

## Definitions

- **False resolution:** an AI-closed ticket with a same-issue repeat contact within 7 days, human rework, or a refund caused by an AI error. Each ticket counts once.
- **True cost per completed issue** = (AI invoice + rework labour) / genuinely completed issues.
- **Refund exposure** is reported separately, so it is not double-counted in the cost.

## Design choices

- **Code for facts, LLM for judgement.** Joins, time windows and arithmetic are deterministic and tested. An LLM is only used where a human would have to read the conversation.
- **Every link is explainable.** Each match records its rule (`email`, `name`, `order_number`).
- **Measured, not assumed.** Ground truth from the generator means every change gets a precision and recall score.
- **Confidence gates the numbers.** Only decisions above the threshold count; the rest wait in a review queue, and failed calls are quarantined rather than guessed.
- **Humans decide the uncertain calls, and the log keeps both answers.** An unreviewed item never counts. A human decision is a new row, never an edit, and the latest review wins, so every number in the report can be traced to who decided it.
- **Retrieval sized to the problem.** The policy is short, so keyword retrieval picks the section; embeddings are the upgrade for a long policy library.
