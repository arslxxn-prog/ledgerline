"""Hard-case evaluation: 40 hand-written ambiguous cases built to break keyword rules.

The synthetic month is generated from templates, so a regex can learn it. These cases use
negation, implied time windows, polite openers and mixed messages instead. This is the fair
test of whether the LLM earns its cost over the rules.

  python -m ledgerline.hard_eval --judge rules
  python -m ledgerline.hard_eval --judge llm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .llm import LLMJudge, RulesJudge
from .retrieval import best_section, load_sections


def to_conversation(text: str) -> str:
    return "\n".join(part.strip() for part in str(text).split("|"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["rules", "llm"], default="rules")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    cases = pd.read_csv(Path(a.data) / "hard_cases.csv", keep_default_na=False)
    sections = load_sections(Path(a.data) / "policy.md")
    judge = RulesJudge() if a.judge == "rules" else LLMJudge(model=a.model, prompt_version=a.prompt_version)

    rows = []
    for c in cases.itertuples():
        original = to_conversation(c.original)
        label = str(c.label).strip().lower() == "true"
        try:
            if c.kind == "repeat":
                v, _ = judge.repeat(original, to_conversation(c.followup_or_reply), 48)
                pred, conf = v.same_issue, v.confidence
            else:
                head, body = best_section(original + " " + c.refund_reason, sections)
                v, _ = judge.policy(f"## {head}\n{body}", original, c.refund_reason, 30.0, False, 48)
                pred, conf = v.contradicts_policy, v.confidence
            rows.append({"case_id": c.case_id, "kind": c.kind, "label": label, "pred": bool(pred),
                         "confidence": conf, "reason": v.reason, "why": c.why, "error": ""})
        except Exception as e:  # record and carry on, like the main pipeline's quarantine
            rows.append({"case_id": c.case_id, "kind": c.kind, "label": label, "pred": None,
                         "confidence": None, "reason": "", "why": c.why, "error": repr(e)[:200]})
    r = pd.DataFrame(rows)
    r["correct"] = r.pred.notna() & (r.label == r.pred)
    print(f"Judge: {judge.name} ({judge.model})\n")
    for kind, g in r.groupby("kind"):
        print(f"{kind:7s} accuracy {g.correct.mean():.0%}  ({g.correct.sum()}/{len(g)})")
    errors = r[r.error != ""]
    print(f"overall accuracy {r.correct.mean():.0%}  (errors counted as wrong: {len(errors)})\n\nWrong calls:")
    for x in r[~r.correct & (r.error == "")].itertuples():
        print(f"  {x.case_id} expected {x.label}, got {x.pred} ({x.confidence:.2f}): {x.why}")
    for x in errors.itertuples():
        print(f"  {x.case_id} ERROR: {x.error}")
    if hasattr(judge, "usage"):
        print(f"\nTokens: {judge.usage['input_tokens']:,} in / {judge.usage['output_tokens']:,} out")
    Path("runs").mkdir(exist_ok=True)
    r.to_csv(f"runs/hard_{judge.name}.csv", index=False)


if __name__ == "__main__":
    main()