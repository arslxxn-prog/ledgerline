"""Workflow 2: energy invoice checking."""
from types import SimpleNamespace

import pandas as pd
import pytest

from ledgerline.energy.check import check
from ledgerline.energy.extract import InvoiceFields, LLMExtractor, RulesExtractor, TruthExtractor, extract_all
from ledgerline.energy.generate import bill, generate
from ledgerline.energy.run import field_accuracy, score


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    f = generate(seed=7, out=tmp_path_factory.mktemp("energy"), n_sites=9, n_months=12)
    for k in f:
        if "mpan" in f[k]:
            f[k]["mpan"] = f[k]["mpan"].astype(str)
    return f


def run_check(data, extractor):
    return check(extract_all(data["invoices"], extractor), data["contracts"], data["meter_reads"])


def test_generator_injects_known_errors(data):
    t = data["truth_invoices"]
    assert set(t["error_type"]) - {"none"}, "some errors must be injected"
    assert (t.loc[t["error_type"] == "none", "overcharge_gbp"].abs() < 0.01).all()
    assert (t.loc[t["error_type"] != "none", "overcharge_gbp"] > 0).all()


def test_checker_is_exact_with_perfect_reading(data):
    flags = run_check(data, TruthExtractor(data["truth_invoices"]))
    s = score(flags, data["truth_invoices"])
    assert (s["precision"], s["recall"], s["type_accuracy"]) == (1.0, 1.0, 1.0)
    assert s["claim_gbp"] == pytest.approx(s["true_overcharge_gbp"], abs=0.05)


def test_rules_read_known_layouts_exactly_and_refuse_unknown(data):
    ex = extract_all(data["invoices"], RulesExtractor())
    unknown = data["invoices"]["supplier"] == "Corewell Power"
    assert ex.loc[unknown.values, "extract_error"].str.contains("unknown invoice layout").all()
    acc = field_accuracy(ex, data["truth_invoices"])
    assert all(v == 1.0 for k, v in acc.items() if k != "read_ok")   # what it reads, it reads right


def test_unreadable_invoices_go_to_review_not_guessed(data):
    flags = run_check(data, RulesExtractor())
    corewell = data["invoices"].loc[data["invoices"]["supplier"] == "Corewell Power", "invoice_id"]
    assert (flags.set_index("invoice_id").loc[corewell, "status"] == "review").all()


def _one_invoice(data, **changes):
    t = data["truth_invoices"]
    r = t[t["error_type"] == "none"].iloc[0]
    fields = {k: r[k] for k in InvoiceFields.model_fields if k not in ("confidence",)} | {"confidence": 1.0}
    row = {"invoice_id": r["invoice_number"], "extract_error": None, **fields, **changes}
    return pd.DataFrame([row])


def test_reading_gate_catches_numbers_that_dont_add_up(data):
    bad = _one_invoice(data, total_gbp=1.00)
    out = check(bad, data["contracts"], data["meter_reads"]).iloc[0]
    assert (out["status"], out["error_type"]) == ("review", "doesnt_add_up")


def test_duplicate_is_charged_in_full(data):
    one = _one_invoice(data)
    twice = pd.concat([one, one.assign(invoice_id="INV-COPY")], ignore_index=True)
    out = check(twice, data["contracts"], data["meter_reads"])
    assert out["status"].tolist() == ["ok", "flagged"]
    assert out.iloc[1]["error_type"] == "duplicate" and out.iloc[1]["overcharge_gbp"] == pytest.approx(one["total_gbp"][0])


def test_undercharge_is_reported_separately(data):
    one = _one_invoice(data)
    r = one.iloc[0]
    b = bill(r.day_kwh, r.night_kwh, r.day_rate_p * 0.8, r.night_rate_p, r.standing_p, r.standing_days)
    low = one.assign(day_rate_p=r.day_rate_p * 0.8, ccl_gbp=b["ccl_gbp"], vat_gbp=b["vat_gbp"], total_gbp=b["total_gbp"])
    out = check(low, data["contracts"], data["meter_reads"]).iloc[0]
    assert out["error_type"] == "undercharge" and out["overcharge_gbp"] < 0


# ---------------------------------------------------------------- Claude reader, with a fake API client
class FakeMessages:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def create(self, **kw):
        assert kw["tool_choice"] == {"type": "tool", "name": "record_verdict"}
        assert "<invoice>" in kw["messages"][0]["content"]
        self.calls += 1
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=self.outputs.pop(0))],
                               usage=SimpleNamespace(input_tokens=600, output_tokens=150))


def test_llm_reader_validates_retries_and_caches(tmp_path, monkeypatch, data):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    ex = LLMExtractor(model="test-model", cache_path=tmp_path / "c.sqlite")
    r = data["truth_invoices"].iloc[0]
    good = {k: (str(r[k]) if k in ("period_start", "period_end", "mpan", "invoice_number") else r[k])
            for k in InvoiceFields.model_fields if k != "confidence"} | {"confidence": 0.95}
    good = {k: (v.item() if hasattr(v, "item") else v) for k, v in good.items()}
    bad = {**good, "read_type": "probably actual"}           # not an allowed value -> one retry
    ex.judge.client = SimpleNamespace(messages=FakeMessages([bad, good]))
    text = data["invoices"].iloc[0]["text"]
    f, cached = ex.extract(text)
    assert not cached and f.total_gbp == pytest.approx(r["total_gbp"]) and ex.judge.client.messages.calls == 2
    f2, cached2 = ex.extract(text)
    assert cached2 and f2 == f and ex.judge.client.messages.calls == 2
