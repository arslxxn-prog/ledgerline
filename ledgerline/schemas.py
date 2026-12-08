"""Typed verdicts. Every LLM answer is validated against these before it touches a number."""
from __future__ import annotations

from pydantic import BaseModel, Field


class RepeatVerdict(BaseModel):
    """Is the follow-up about the same unresolved problem as the AI-closed ticket?"""
    same_issue: bool = Field(description="True if the follow-up is about the same unresolved problem")
    confidence: float = Field(ge=0, le=1, description="0-1, how sure you are")
    reason: str = Field(max_length=300, description="One sentence citing the words that decided it")


class PolicyVerdict(BaseModel):
    """Did the AI's reply contradict the brand policy in a way that explains this refund?"""
    contradicts_policy: bool = Field(description="True if the AI reply states something the policy does not allow")
    ai_quote: str = Field(max_length=300, description="The exact words from the AI reply that matter, or ''")
    policy_quote: str = Field(max_length=300, description="The policy sentence it contradicts or follows, or ''")
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=300)
