"""Typed verdicts. Every LLM answer is validated against these before it touches a number.

Strict where it matters: the boolean and the confidence drive the report, so they must be valid.
Lenient where it doesn't: an over-long explanation is trimmed rather than failing the call
(failure log #2: the model wrote a 300+ character reason and the whole run crashed).
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

TEXT_LIMIT = 300


def clip(value, limit: int = TEXT_LIMIT) -> str:
    text = ("" if value is None else str(value)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class RepeatVerdict(BaseModel):
    """Is the follow-up about the same unresolved problem as the AI-closed ticket?"""
    same_issue: bool = Field(description="True if the follow-up is about the same unresolved problem")
    confidence: float = Field(ge=0, le=1, description="0-1, how sure you are")
    reason: str = Field(description="One short sentence, under 40 words, citing the words that decided it")

    @field_validator("reason", mode="before")
    @classmethod
    def _clip(cls, v):
        return clip(v)


class PolicyVerdict(BaseModel):
    """Did the AI's reply contradict the brand policy in a way that explains this refund?"""
    contradicts_policy: bool = Field(description="True if the AI reply states something the policy does not allow")
    ai_quote: str = Field(description="The exact words from the AI reply that matter, or ''")
    policy_quote: str = Field(description="The policy sentence it contradicts or follows, or ''")
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(description="One short sentence, under 40 words")

    @field_validator("ai_quote", "policy_quote", "reason", mode="before")
    @classmethod
    def _clip(cls, v):
        return clip(v)