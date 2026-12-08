# Ledgerline

An internal AI workflow that checks whether AI customer service is really worth what it costs.

AI support vendors bill per "resolution", but their dashboards count a ticket as resolved even when the customer comes back days later, a human has to redo the work, or a refund follows. Ledgerline reconciles three exports (helpdesk tickets, Shopify refunds, AI vendor invoice) into one number a manager can defend: **true cost per genuinely completed issue**.

> All data in this repo is synthetic, generated with known ground truth so every step can be measured.

## Status: week 2 of 3 (AI judgement layer)

| Done | Next |
| --- | --- |
| Week 1: synthetic data with ground truth, matcher, formulas, baselines | Run the LLM judge with your key and record scores in `evals.csv` |
| Week 2: repeat-contact classifier and policy checker (rules and Claude) | Iterate prompts (v2) on the wrong calls; start the failure log |
| Week 2: policy retrieval, confidence routing, error quarantine, audit log | Week 3: review queue UI, PDF report, second workflow on the same core |
| Week 2: evaluation harness plus 40 hand-written hard cases; 17 tests | |

## Week 1 result (seed 42)

|                          | Vendor dashboard | Naive count | Ground truth |
| ------------------------ | ---------------: | ----------: | -----------: |
| Counted as completed     | 1,700 | 1,029 | 1,384 |
| False resolution rate    | 0% | 39.5% | 18.6% |
| Refund exposure          | £0 | £11,154 | £3,271 |
| Cost per completed issue | £0.85 | £1.75 | £1.30 |

The real cost is about 53% higher than the vendor's number. But naive counting, where every repeat contact and every refund counts against the AI, overstates the failure rate by more than double: its flags are right only 47% of the time. Telling a same-issue follow-up from a new question, and a correctly processed return from an AI mistake, is a judgement call. That is exactly where the LLM steps in week 2 come in, and they have to beat the naive baseline (precision 0.47) to earn their place.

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

Each `eval` run appends a row to `evals.csv` (scores, review share, tokens, time) and saves its wrong calls to `runs/` for the failure log.

## Week 2 results so far

| Judge | Hard cases (40) | Synthetic month: false-resolution rate vs truth 18.7% |
| --- | ---: | ---: |
| Naive (count everything) | n/a | 37.3% |
| Keyword rules | 50% | 20.3% |
| Claude (LLM) | run it | run it |

The rules look good on the synthetic month only because it is generated from templates a regex can learn. On hand-written cases with negation, implied time windows and mixed messages they drop to 50%. That gap is what the LLM has to close to justify its cost.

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
ledgerline/eval.py       end-to-end evaluation against ground truth, appends to evals.csv
ledgerline/hard_eval.py  scores a judge on data/hard_cases.csv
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
- **Retrieval sized to the problem.** The policy is short, so keyword retrieval picks the section; embeddings are the upgrade for a long policy library.
