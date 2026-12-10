"""Reading invoices: turn supplier text into validated numbers.

  RulesExtractor : regular expressions written for the two supplier layouts we have seen before.
                   A new supplier layout means new patterns; until then it fails loudly.
  LLMExtractor   : Claude reads any layout and fills the same schema (forced tool call, Pydantic
                   validation, one retry, disk cache), reusing the week-2 plumbing.
  TruthExtractor : reads the answer key. Used to test the checker on its own, separately from reading.

The extractor never decides whether a bill is wrong. That is the checker's job (check.py).
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field


class InvoiceFields(BaseModel):
    """Record the figures exactly as printed on the invoice, in normalised units."""
    invoice_number: str
    mpan: str = Field(description="13-digit supply point number (MPAN / meter point / SUPPLY)")
    period_start: date
    period_end: date
    day_kwh: float = Field(ge=0)
    night_kwh: float = Field(ge=0)
    day_rate_p: float = Field(ge=0, description="pence per kWh")
    night_rate_p: float = Field(ge=0, description="pence per kWh")
    standing_p: float = Field(ge=0, description="standing charge, pence per day")
    standing_days: int = Field(ge=0)
    ccl_gbp: Optional[float] = None
    vat_gbp: Optional[float] = None
    total_gbp: float
    read_type: Literal["actual", "estimated"]
    confidence: float = Field(ge=0, le=1)


FIELDS = [f for f in InvoiceFields.model_fields if f != "confidence"]


def _num(s: str) -> float:
    return float(s.replace(",", "").replace("£", ""))


# ---------------------------------------------------------------- rules baseline
class RulesExtractor:
    name, model, usage = "rules", "regex-v1", {"input_tokens": 0, "output_tokens": 0}

    NORTHGRID = {
        "invoice_number": r"Invoice number:\s*(\S+)", "mpan": r"\(MPAN\):\s*(\d{13})",
        "period": r"Billing period:\s*(\d\d/\d\d/\d{4}) to (\d\d/\d\d/\d{4})", "read": r"read type:\s*([AE])",
        "day": r"Day units\s+([\d,]+) kWh @ ([\d.]+) p/kWh", "night": r"Night units\s+([\d,]+) kWh @ ([\d.]+) p/kWh",
        "standing": r"Standing charge (\d+) days @ ([\d.]+) p/day", "ccl": r"Climate Change Levy\s+£([\d,]+\.\d{2})",
        "vat": r"VAT @ 20%\s+£([\d,]+\.\d{2})", "total": r"TOTAL DUE\s+£([\d,]+\.\d{2})",
    }
    BRIGHTWATT = {
        "invoice_number": r"bill ref (\S+)", "mpan": r"meter point (\d{13})",
        "period": r"covering (\d\d \w+ \d{4}) - (\d\d \w+ \d{4})", "read": r"Reading: (actual|ESTIMATED)",
        "day": r"([\d,]+) kWh during the day at £([\d.]+) per kWh", "night": r"([\d,]+) kWh overnight at £([\d.]+) per kWh",
        "standing": r"Daily charge: £([\d.]+) x (\d+) days", "ccl": r"CCL: £([\d,]+\.\d{2})",
        "vat": r"VAT \(20%\): £([\d,]+\.\d{2})", "total": r"Amount to pay: £([\d,]+\.\d{2})",
    }

    def extract(self, text: str) -> tuple[InvoiceFields, bool]:
        if text.startswith("NORTHGRID"):
            p, fmt = self.NORTHGRID, "%d/%m/%Y"
        elif text.startswith("Brightwatt"):
            p, fmt = self.BRIGHTWATT, "%d %B %Y"
        else:
            raise ValueError("unknown invoice layout: no rules written for this supplier")
        m = {k: re.search(v, text) for k, v in p.items()}
        missing = [k for k, v in m.items() if v is None]
        if missing:
            raise ValueError(f"rules could not find: {missing}")
        brightwatt = p is self.BRIGHTWATT
        scale = 100 if brightwatt else 1                      # £/kWh -> p/kWh
        if brightwatt:
            standing_p, days = _num(m["standing"].group(1)) * 100, int(m["standing"].group(2))
        else:
            days, standing_p = int(m["standing"].group(1)), _num(m["standing"].group(2))
        return InvoiceFields(
            invoice_number=m["invoice_number"].group(1), mpan=m["mpan"].group(1),
            period_start=datetime.strptime(m["period"].group(1), fmt).date(),
            period_end=datetime.strptime(m["period"].group(2), fmt).date(),
            day_kwh=_num(m["day"].group(1)), day_rate_p=round(_num(m["day"].group(2)) * scale, 4),
            night_kwh=_num(m["night"].group(1)), night_rate_p=round(_num(m["night"].group(2)) * scale, 4),
            standing_p=round(standing_p, 4), standing_days=days, ccl_gbp=_num(m["ccl"].group(1)),
            vat_gbp=_num(m["vat"].group(1)), total_gbp=_num(m["total"].group(1)),
            read_type="estimated" if m["read"].group(1).upper().startswith("E") else "actual", confidence=0.9,
        ), False


# ---------------------------------------------------------------- Claude
class LLMExtractor:
    """Wraps the week-2 LLMJudge so caching, retries and token counting are shared."""
    name = "llm"

    def __init__(self, prompt_version: str = "v2", **kw):
        from ..llm import LLMJudge, load_prompt
        self.judge = LLMJudge(max_tokens=600, **kw)   # the cache key includes the prompt text, so versions never mix
        self.model, self.usage, self.prompt_version = self.judge.model, self.judge.usage, prompt_version
        self.prompt = load_prompt("invoice_extract", prompt_version)

    def extract(self, text: str) -> tuple[InvoiceFields, bool]:
        return self.judge._call(self.prompt.format(invoice=text), InvoiceFields)


# ---------------------------------------------------------------- answer key
class TruthExtractor:
    name, model, usage = "truth", "answer-key", {"input_tokens": 0, "output_tokens": 0}

    def __init__(self, truth: pd.DataFrame):
        self.rows = truth.set_index("invoice_number")

    def extract_id(self, invoice_id: str) -> tuple[InvoiceFields, bool]:
        r = self.rows.loc[invoice_id]
        return InvoiceFields(invoice_number=invoice_id, confidence=1.0,
                             **{k: r[k] for k in FIELDS if k != "invoice_number"}), False


def extract_all(invoices: pd.DataFrame, extractor, workers: int = 8) -> pd.DataFrame:
    """One row per invoice: the extracted fields, or the error that stopped extraction."""
    from concurrent.futures import ThreadPoolExecutor

    def one(row):
        try:
            if isinstance(extractor, TruthExtractor):
                f, cached = extractor.extract_id(row.invoice_id)
            else:
                f, cached = extractor.extract(row.text)
            return {"invoice_id": row.invoice_id, "extract_error": None, "cached": cached, **f.model_dump()}
        except Exception as e:  # a bad read is recorded and routed to review, never guessed
            return {"invoice_id": row.invoice_id, "extract_error": f"{type(e).__name__}: {str(e)[:200]}"}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, invoices.itertuples()))
    return pd.DataFrame(rows)
