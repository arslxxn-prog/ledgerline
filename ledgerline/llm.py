"""Judges: who answers the two judgement questions.

  RulesJudge : keyword rules, no API key. A second baseline, and lets the pipeline run offline.
  LLMJudge   : Claude via the Anthropic API, structured output through a forced tool call,
               validated by Pydantic, cached on disk so repeated eval runs cost nothing.

Both expose the same two methods, so the pipeline does not care which one it is given.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .schemas import PolicyVerdict, RepeatVerdict

PROMPTS = Path(__file__).parent / "prompts"


def load_prompt(name: str, version: str) -> str:
    return (PROMPTS / f"{name}_{version}.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- rules baseline

CHASE = re.compile(r"\b(still|any news|any update|following up|hasn'?t|haven'?t|nothing has|nobody|doesn'?t (fit|work)|"
                   r"wrong size|not right|came damaged|damaged as well|where'?s the|now been)\b", re.I)
NEW_Q = re.compile(r"\b(do you|can i|could i|different question|quick one|loved)\b", re.I)
DAYS = re.compile(r"(\d+)[- ]day", re.I)
NO_LIMIT = re.compile(r"\b(no (real )?time limit|anytime|whenever)\b", re.I)


class RulesJudge:
    name, model, usage = "rules", "regex-v1", {"input_tokens": 0, "output_tokens": 0}

    def repeat(self, original: str, followup: str, hours: float) -> tuple[RepeatVerdict, bool]:
        if CHASE.search(followup):
            return RepeatVerdict(same_issue=True, confidence=0.8, reason="Follow-up chases the original problem"), False
        if NEW_Q.search(followup):
            return RepeatVerdict(same_issue=False, confidence=0.75, reason="Follow-up asks a new question"), False
        return RepeatVerdict(same_issue=False, confidence=0.5, reason="No clear signal"), False

    def policy(self, policy: str, conversation: str, refund_reason: str, amount: float, partial: bool,
               hours: float) -> tuple[PolicyVerdict, bool]:
        ai_text = " ".join(l for l in conversation.splitlines() if l.startswith("AI:"))
        days = [int(d) for d in DAYS.findall(ai_text)]
        if any(d > 30 for d in days) or NO_LIMIT.search(ai_text):
            return PolicyVerdict(contradicts_policy=True, ai_quote=ai_text[:200], policy_quote="30 days",
                                 confidence=0.9, reason="AI offered a window beyond 30 days"), False
        return PolicyVerdict(contradicts_policy=False, ai_quote="", policy_quote="", confidence=0.8,
                             reason="No out-of-policy promise found"), False


# ---------------------------------------------------------------- LLM judge

class LLMJudge:
    """Calls Claude with a forced tool so the answer is always schema-shaped JSON."""
    name = "llm"

    def __init__(self, model: str | None = None, prompt_version: str = "v1",
                 cache_path: str | Path = ".cache/llm.sqlite", max_tokens: int = 400):
        import anthropic  # imported here so the offline path never needs the package or a key
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY in your environment to use the LLM judge.")
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model or os.environ.get("LEDGERLINE_MODEL", "claude-haiku-5-5")
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(cache_path, check_same_thread=False)
        self.cache.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self._lock = threading.Lock()
        self.prompts = {"repeat": load_prompt("repeat", prompt_version), "policy": load_prompt("policy", prompt_version)}

    def _call(self, prompt: str, schema: type[BaseModel]) -> tuple[BaseModel, bool]:
        key = hashlib.sha256(f"{self.model}|{self.prompt_version}|{schema.__name__}|{prompt}".encode()).hexdigest()
        with self._lock:
            row = self.cache.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        if row:
            return schema.model_validate_json(row[0]), True
        tool = {"name": "record_verdict", "description": schema.__doc__ or "Record the verdict",
                "input_schema": schema.model_json_schema()}
        last_err = None
        for _ in range(2):  # one retry if the model returns something that fails validation
            msg = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, tools=[tool],
                tool_choice={"type": "tool", "name": "record_verdict"},
                messages=[{"role": "user", "content": prompt}])
            with self._lock:
                self.usage["input_tokens"] += msg.usage.input_tokens
                self.usage["output_tokens"] += msg.usage.output_tokens
            block = next((b for b in msg.content if b.type == "tool_use"), None)
            try:
                verdict = schema.model_validate(block.input if block else {})
                with self._lock:
                    self.cache.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, verdict.model_dump_json()))
                    self.cache.commit()
                return verdict, False
            except ValidationError as e:
                last_err = e
        raise last_err

    def repeat(self, original: str, followup: str, hours: float):
        return self._call(self.prompts["repeat"].format(original=original, followup=followup, hours=hours), RepeatVerdict)

    def policy(self, policy: str, conversation: str, refund_reason: str, amount: float, partial: bool, hours: float):
        prompt = self.prompts["policy"].format(policy=policy, conversation=conversation, refund_reason=refund_reason,
                                               amount=amount, partial_note=" (partial refund)" if partial else "",
                                               hours=hours)
        return self._call(prompt, PolicyVerdict)


def input_hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]
