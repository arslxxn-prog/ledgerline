"""Week 2 tests: retrieval, routing, quarantine, audit log, and LLM output handling (with a fake client)."""
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from ledgerline.audit import AuditLog
from ledgerline.judging import counted, format_conversation, judge_repeats
from ledgerline.llm import LLMJudge, RulesJudge
from ledgerline.retrieval import best_section, load_sections
from ledgerline.schemas import RepeatVerdict

POLICY = "data/policy.md"


def test_retrieval_picks_the_right_section():
    s = load_sections(POLICY)
    assert best_section("Customer wants to return opened liners after 6 weeks", s)[0] == "Returns"
    assert best_section("Ordered at 3pm, when does it ship? tracking", s)[0] == "Shipping"
    assert best_section("Item arrived damaged, photo attached", s)[0] == "Damaged or faulty items"


def test_format_conversation():
    msgs = json.dumps([{"role": "customer", "text": "Hi"}, {"role": "ai", "text": "Hello"}])
    assert format_conversation(msgs) == "Customer: Hi\nAI: Hello"


class FixedJudge:
    """Returns a scripted verdict per follow-up id; 'boom' raises to test quarantine."""
    name, model, prompt_version, usage = "fixed", "test", "t1", {"input_tokens": 0, "output_tokens": 0}

    def __init__(self, script):
        self.script = script

    def repeat(self, original, followup, hours):
        same, conf = self.script[followup]
        if same == "boom":
            raise RuntimeError("API down")
        return RepeatVerdict(same_issue=same, confidence=conf, reason="scripted"), False


def _tickets(ids_texts):
    return pd.DataFrame([{"ticket_id": i, "messages": json.dumps([{"role": "customer", "text": t}])}
                         for i, t in ids_texts])


def test_routing_review_and_quarantine(tmp_path):
    tickets = _tickets([("A", "orig"), ("F1", "hi"), ("F2", "lo"), ("F3", "err")])
    pairs = pd.DataFrame({"ticket_id": ["A"] * 3, "followup_ticket_id": ["F1", "F2", "F3"],
                          "hours_after_close": [5.0, 6.0, 7.0], "match_rule": ["email"] * 3})
    judge = FixedJudge({"Customer: hi": (True, 0.9), "Customer: lo": (True, 0.4), "Customer: err": ("boom", 0)})
    audit = AuditLog(tmp_path / "a.sqlite")
    out = judge_repeats(pairs, tickets, judge, audit, threshold=0.7, workers=1)
    assert list(out.route) == ["auto", "review", "error"]
    # only the confident positive counts against the AI
    assert list(counted(out, "same_issue")(out)) == [True, False, False]
    assert audit.count(audit.run_id) == 3
    row = audit.db.execute("SELECT error FROM decisions WHERE route='error'").fetchone()
    assert "API down" in row[0]


def test_audit_log_is_insert_only_api(tmp_path):
    audit = AuditLog(tmp_path / "a.sqlite")
    assert not any(hasattr(audit, m) for m in ("update", "delete"))


def test_rules_judge_policy_flags_long_window():
    v, _ = RulesJudge().policy("", "Customer: return?\nAI: You have 90 days to return.", "return", 20, False, 10)
    assert v.contradicts_policy


# ---- LLMJudge with a fake Anthropic client: structured output, validation retry, cache

class FakeMessages:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def create(self, **kw):
        assert kw["tool_choice"] == {"type": "tool", "name": "record_verdict"}
        self.calls += 1
        payload = self.outputs.pop(0)
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=payload)],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def make_llm(tmp_path, monkeypatch, outputs):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    j = LLMJudge(model="test-model", cache_path=tmp_path / "cache.sqlite")
    j.client = SimpleNamespace(messages=FakeMessages(outputs))
    return j


def test_llm_parses_retries_and_caches(tmp_path, monkeypatch):
    bad = {"same_issue": True, "confidence": 7, "reason": "x"}           # confidence out of range -> retry
    good = {"same_issue": True, "confidence": 0.92, "reason": "Customer chases the label"}
    j = make_llm(tmp_path, monkeypatch, [bad, good])
    v, cached = j.repeat("Customer: return?", "Customer: where's my label?", 30)
    assert (v.same_issue, v.confidence, cached) == (True, 0.92, False)
    assert j.client.messages.calls == 2 and j.usage == {"input_tokens": 200, "output_tokens": 40}
    v2, cached2 = j.repeat("Customer: return?", "Customer: where's my label?", 30)
    assert cached2 and v2 == v and j.client.messages.calls == 2   # served from cache, no new call


def test_llm_raises_after_second_invalid_output(tmp_path, monkeypatch):
    j = make_llm(tmp_path, monkeypatch, [{"same_issue": "maybe"}, {"confidence": 2}])
    with pytest.raises(Exception):
        j.repeat("a", "b", 1)


def test_long_reason_is_trimmed_not_failed():
    from ledgerline.schemas import PolicyVerdict
    v = PolicyVerdict(contradicts_policy=True, ai_quote="x" * 500, policy_quote="", confidence=0.9, reason="y" * 500)
    assert len(v.reason) == 300 and len(v.ai_quote) == 300 and v.contradicts_policy


def test_bad_confidence_still_fails():
    from pydantic import ValidationError
    from ledgerline.schemas import RepeatVerdict
    with pytest.raises(ValidationError):
        RepeatVerdict(same_issue=True, confidence=1.5, reason="ok")