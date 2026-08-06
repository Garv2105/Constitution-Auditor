"""
Structured output schemas.

Every LLM call in this project is forced through one of these Pydantic
models via Anthropic tool-calling (function-calling schema), so the model's
output is guaranteed to be parseable JSON with the right shape and types --
never "hope the text looks like JSON".
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNCLEAR = "unclear"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RetrievedArticle(BaseModel):
    """One candidate constitutional article surfaced by retrieval."""
    article_id: str
    number: str
    title: str
    score: float


class ClauseCheck(BaseModel):
    """
    The result of checking one draft-bill clause against one constitutional
    article. This is the core structured output the LLM must produce.
    """
    rule_id: str = Field(description="ID of the constitutional article being checked, e.g. 'art_21'")
    verdict: Verdict
    evidence_quote: str = Field(
        default="",
        description="Exact substring copied from the draft clause that supports the verdict. "
                     "Empty string only if verdict is 'unclear'.",
    )
    article_text_cited: str = Field(
        default="",
        description="Exact substring copied from the constitutional article text that the "
                     "verdict relies on.",
    )
    confidence: Confidence
    reasoning: str = Field(description="One or two sentence plain-language explanation.")

    @field_validator("reasoning")
    @classmethod
    def reasoning_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("reasoning must not be empty")
        return v


class GuardrailResult(BaseModel):
    """Output of the post-hoc grounding/citation-verification guardrail."""
    rule_id: str
    citation_verified: bool
    article_citation_verified: bool
    final_verdict: Verdict
    downgraded_reason: Optional[str] = None


class ClauseAuditReport(BaseModel):
    """Full audit of a single draft clause against every retrieved article."""
    clause_id: str
    clause_text: str
    retrieved_articles: List[RetrievedArticle]
    checks: List[GuardrailResult]
    tool_calls_used: int
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cache_hit: bool = False


class DocumentAuditReport(BaseModel):
    """Full audit of a document (all clauses)."""
    document_name: str
    clause_reports: List[ClauseAuditReport]
    total_cost_usd: float
    total_latency_ms: float
    flagged_count: int
    pass_count: int
    unclear_count: int
