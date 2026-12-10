"""Week 3: the review screen loads, records a decision, and the counters move. Runs without a browser."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
from ledgerline.audit import AuditLog  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_review_screen_records_a_decision(tmp_path, monkeypatch):
    # A throwaway audit log with one uncertain call on real ticket ids from the synthetic data
    import pandas as pd
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv").ticket_id.tolist()
    log = AuditLog(tmp_path / "audit.sqlite")
    log.log(stage="repeat", ticket_id=tickets[0], other_id=tickets[1], judge="llm", model="m", prompt_version="v1",
            input_hash="h", verdict={"same_issue": False, "confidence": 0.4, "reason": "unclear"},
            confidence=0.4, route="review")
    log.commit()
    monkeypatch.setenv("LEDGERLINE_AUDIT", str(tmp_path / "audit.sqlite"))
    monkeypatch.setenv("LEDGERLINE_DATA", str(ROOT / "data"))

    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Waiting for review"] == "1"

    # No name -> refuses to record
    [b for b in at.button if b.label.startswith("Yes")][0].click().run()
    assert {m.label: m.value for m in at.metric}["Reviewed"] == "0"

    at.sidebar.text_input[2].input("Arslaan").run()
    [b for b in at.button if b.label.startswith("Yes")][0].click().run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Waiting for review"] == "0" and metrics["Reviewed"] == "1"
    assert metrics["You disagreed with the model"] == "1"  # model said No, reviewer said Yes
