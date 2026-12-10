# Failure log

Every wrong result found while building Ledgerline: what happened, why, the fix, and the lesson.
Newest first.

## 7. Claude left the levy and VAT blank on one supplier's invoices
- **Symptom:** in the energy workflow, the full Claude run was perfect on the money (all 44 overcharges, £46,459) but read the levy and VAT exactly on only 91-92% of invoices.
- **Investigation:** the run now prints every wrong field with the supplier and what was read. All 26 levy misses and all 25 VAT misses were blank values on Corewell invoices, which label them `levy=` and `tax=`. The prompt never said those words mean CCL and VAT, so the model declined to guess. The reading gate stayed quiet because a blank is filled from arithmetic, not trusted.
- **Fix:** prompt v2 adds one line naming the label synonyms (levy, tax, gross). Prompt v1 is kept for comparison, and `--prompt` and `--supplier` let one supplier be re-measured on its own.
- **Result:** on Corewell's 99 invoices, levy 74% to **100%** and VAT 75% to **100%**, with the same results and no new errors. The re-test cost about a third of a full run.
- **Lesson:** a perfect headline number can hide a weak field. Measuring every field, split by source, turned "it works" into a specific, one-line fix. A blank that admits it doesn't know is safer than a confident guess, but it still needs fixing.

## 6. Repeat-contact precision 0.76: the labels were wrong, not the model
- **Symptom:** Claude's same-issue precision was 0.76, lower than the keyword rules (0.84).
- **Investigation:** read all 12 wrong calls in `runs/*_repeat_errors.csv`. Eleven were cases where Claude said "same issue" and the ground truth said no. Most were coincidental second tickets from the same customer ("Where is my order? It's been a week" after a promised replacement), which plainly *are* the same issue. The generator labelled anything it had not deliberately planted as "not the same". One more was a generator bug: a timothy-hay question paired with a "the liner doesn't fit" follow-up.
- **Fix:** generator v2 gives each customer at most one storyline per month and matches product questions, answers and follow-ups as sets. No prompt change.
- **Result:** precision 0.76 to **1.00**, recall 1.00. The engine then matched the true false-resolution rate exactly (19.1% vs 19.1%).
- **Lesson:** check the ground truth before tuning the model. Tuning the prompt first would have taught the model to agree with bad labels.

## 5. Hard case H15: model and label disagree on an ambiguous case
- **Symptom:** the only wrong call out of 40 hard cases. "Nobody told me I'd pay return postage" after a return was approved. Labelled same issue; Claude said new issue at 0.70 confidence.
- **Analysis:** both readings are defensible. It is a complaint about the same return, but not a sign the AI's resolution failed.
- **Fix:** none yet. Candidate: a third label, "unclear", that always routes to human review.
- **Lesson:** label quality sets the ceiling on what an evaluation can measure. Ambiguous cases should be designed to go to a human, not to be scored as right or wrong.

## 4. An over-long explanation crashed the whole run
- **Symptom:** `hard_eval` crashed on the first policy case with a Pydantic `string_too_long` error.
- **Cause:** the model's `reason` exceeded the 300-character schema limit twice (initial call plus retry). Explanations were validated as strictly as decisions, and `hard_eval` had no quarantine.
- **Fix:** decisions and confidence stay strictly validated; explanation fields are trimmed. `hard_eval` now records a failed case as an error and continues. Two tests added.
- **Lesson:** be strict where a value drives a number and lenient where it is only for humans to read. One bad output should never stop a batch.

## 3. API calls returned "400, no body"
- **Symptom:** every call failed with an unexplained 400, including a minimal "say hi" call outside the project.
- **Cause:** the API key environment variable held a single character. A keystroke had been captured instead of the pasted key.
- **Fix:** set the key from the clipboard (`(Get-Clipboard).Trim()`) and check its length and prefix before running.
- **Lesson:** when a call fails with no detail, isolate it. A one-line test outside the codebase showed the problem was configuration, not code.

## 2. The rules judge scored 88% on the hard cases: a scoring bug
- **Symptom:** keyword rules scored 88% on cases designed to break them, which was implausible.
- **Cause:** pandas reads the CSV's `true`/`false` as booleans, and the code compared them with the string `"true"`, so every label was read as False.
- **Fix:** parse the label explicitly. The real rules score is **50%**.
- **Lesson:** sanity-check the evaluation harness itself. A surprisingly good score is a bug report until proven otherwise.

## 1. Follow-ups from a second email address were missed
- **Symptom:** in week 1 the oracle judge, which uses ground truth, missed 2 of 314 real false resolutions.
- **Cause:** the customer followed up from a different email. Both tickets carried the same order number, but matching only used the customer key.
- **Fix:** repeat contacts also link on a shared order number (`match_rule = order_number`). A test covers it.
- **Lesson:** the deterministic half caps the AI half. No judge can catch a failure that matching never hands to it.
