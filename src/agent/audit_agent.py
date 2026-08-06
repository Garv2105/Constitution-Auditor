"""
Agent loop.

For each clause in the draft document:
  1. Retrieve top-k candidate constitutional articles (TF-IDF).
  2. For each candidate above a relevance floor, ask the LLM for a
     structured ClauseCheck (forced tool-call).
  3. Run the check through guardrails (evidence verification).
  4. If the result is "unclear" AND retrieval confidence was borderline,
     do one cross-reference hop: re-query retrieval with the article's own
     title/text as an expanded query, to catch cases where the relevant
     article is reachable only via a related provision (e.g. a detention
     clause that's really about Article 22 procedure, found only after
     first landing on Article 21). Capped at MAX_HOPS.
  5. Stop when every retrieved candidate has a guardrail-verified verdict,
     or MAX_HOPS is reached -- whichever comes first.

Failure/retry handling: a malformed tool response (schema validation
error) is retried once with an explicit correction note appended to the
prompt; if it fails twice, the clause/article pair is recorded as
"unclear" with reason "model_error" rather than silently dropped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

from pydantic import ValidationError

from src.agent.llm_client import LLMClient, estimate_cost_usd
from src.agent.observability import Tracer
from src.guardrails.verify import check_prompt_injection, verify_clause_check
from src.ingest.chunk import ArticleChunk, ClauseChunk
from src.retrieval.retriever import TfidfRetriever
from src.schemas import ClauseAuditReport, ClauseCheck, DocumentAuditReport, GuardrailResult

MAX_HOPS = 2
RELEVANCE_FLOOR = 0.05  # below this TF-IDF score, don't bother asking the LLM
TOP_K = 3

_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "rule_id": {"type": "string"},
        "verdict": {"type": "string", "enum": ["pass", "fail", "unclear"]},
        "evidence_quote": {"type": "string"},
        "article_text_cited": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reasoning": {"type": "string"},
    },
    "required": ["rule_id", "verdict", "confidence", "reasoning"],
}

_SYSTEM_PROMPT = (
    "You are a constitutional-compliance analyst reviewing a draft bill clause "
    "against one article of the Indian Constitution. You must ground every "
    "verdict in exact substrings: evidence_quote must be copied verbatim from "
    "the clause, and article_text_cited must be copied verbatim from the "
    "article text. If the clause does not clearly conflict with or clearly "
    "satisfy the article, return verdict='unclear' and leave the quote fields "
    "empty rather than guessing. Never invent a quote that isn't present in "
    "the source text you were given."
)


def _build_prompt(clause: ClauseChunk, article: ArticleChunk) -> str:
    return (
        f"CLAUSE:\n{clause.text}\nARTICLE {article.number}\n\n"
        f"RULE_ID: {article.id}\n"
        f"ARTICLE TEXT: {article.text}"
    )


def _call_with_retry(client: LLMClient, system: str, prompt: str, tracer: Tracer) -> Optional[ClauseCheck]:
    for attempt in range(2):
        resp = client.call_tool(system, prompt, "clause_check", _TOOL_SCHEMA)
        tracer.log(
            "llm_call", attempt=attempt, tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out, latency_ms=resp.latency_ms, raw=resp.parsed,
        )
        try:
            return ClauseCheck(**resp.parsed), resp
        except ValidationError as e:
            tracer.log("llm_call_validation_error", attempt=attempt, error=str(e))
            prompt = prompt + f"\n\nYour previous response was invalid ({e}). Return valid JSON matching the schema."
    return None, None


def audit_clause(
    clause: ClauseChunk,
    retriever: TfidfRetriever,
    client: LLMClient,
    tracer: Tracer,
) -> ClauseAuditReport:
    start = time.perf_counter()
    tool_calls = 0
    tokens_in_total = tokens_out_total = 0

    injection_flag = check_prompt_injection(clause.text)
    if injection_flag:
        tracer.log("guardrail_input_blocked", clause_id=clause.id, reason=injection_flag)
        return ClauseAuditReport(
            clause_id=clause.id, clause_text=clause.text, retrieved_articles=[],
            checks=[GuardrailResult(
                rule_id="INPUT_GUARDRAIL", citation_verified=False,
                article_citation_verified=False, final_verdict="unclear",
                downgraded_reason=injection_flag,
            )],
            tool_calls_used=0, tokens_in=0, tokens_out=0, latency_ms=0.0,
        )

    hits = retriever.search(clause.text, top_k=TOP_K)
    tracer.log("retrieval", clause_id=clause.id, hits=[(h.article.id, h.score) for h in hits])

    retrieved_meta = [
        {"article_id": h.article.id, "number": h.article.number, "title": h.article.title, "score": h.score}
        for h in hits
    ]

    checks: List[GuardrailResult] = []
    hops = 0
    for hit in hits:
        if hit.score < RELEVANCE_FLOOR:
            continue
        prompt = _build_prompt(clause, hit.article)
        result = _call_with_retry(client, _SYSTEM_PROMPT, prompt, tracer)
        tool_calls += 1
        if result is None or result[0] is None:
            checks.append(GuardrailResult(
                rule_id=hit.article.id, citation_verified=False, article_citation_verified=False,
                final_verdict="unclear", downgraded_reason="model_error: invalid structured output after retry",
            ))
            continue
        clause_check, resp = result
        tokens_in_total += resp.tokens_in
        tokens_out_total += resp.tokens_out

        guardrail_result = verify_clause_check(clause_check, clause.text, hit.article.text)
        tracer.log(
            "guardrail_check", clause_id=clause.id, rule_id=hit.article.id,
            model_verdict=clause_check.verdict, final_verdict=guardrail_result.final_verdict,
            downgraded_reason=guardrail_result.downgraded_reason,
        )
        checks.append(guardrail_result)

        # Cross-reference hop: if unclear and this was the top hit, try a
        # query expansion using the article's own text to surface a more
        # specific related provision (agentic multi-step behavior).
        if guardrail_result.final_verdict == "unclear" and hop_eligible(hit.score) and hops < MAX_HOPS:
            hops += 1
            expanded_query = f"{clause.text} {hit.article.title}"
            extra_hits = retriever.search(expanded_query, top_k=1)
            if extra_hits and extra_hits[0].article.id not in {h.article.id for h in hits}:
                hits.append(extra_hits[0])
                tracer.log("agent_hop", clause_id=clause.id, hop_number=hops, expanded_query=expanded_query,
                           new_article=extra_hits[0].article.id)

    latency_ms = (time.perf_counter() - start) * 1000
    tracer.log("clause_complete", clause_id=clause.id, tool_calls=tool_calls,
               tokens_in=tokens_in_total, tokens_out=tokens_out_total, latency_ms=latency_ms)

    return ClauseAuditReport(
        clause_id=clause.id, clause_text=clause.text, retrieved_articles=retrieved_meta,
        checks=checks, tool_calls_used=tool_calls, tokens_in=tokens_in_total,
        tokens_out=tokens_out_total, latency_ms=latency_ms,
    )


def hop_eligible(top_score: float) -> bool:
    """Only spend a cross-reference hop when retrieval was borderline
    (not confidently relevant, not confidently irrelevant) -- this is the
    explicit stop-condition logic that keeps the agent from hopping
    forever on clearly-irrelevant clauses."""
    return 0.03 < top_score < 0.25


def audit_document(
    document_name: str,
    clauses: List[ClauseChunk],
    retriever: TfidfRetriever,
    client: LLMClient,
    trace_path: str,
) -> DocumentAuditReport:
    clause_reports = []
    with Tracer(trace_path, document_name) as tracer:
        tracer.log("document_start", document_name=document_name, num_clauses=len(clauses))
        for clause in clauses:
            report = audit_clause(clause, retriever, client, tracer)
            clause_reports.append(report)
        tracer.log("document_complete", document_name=document_name)

    pricing_key = getattr(client, "pricing_key", "anthropic")
    total_cost = sum(estimate_cost_usd(r.tokens_in, r.tokens_out, pricing_key) for r in clause_reports)
    total_latency = sum(r.latency_ms for r in clause_reports)
    flagged = sum(1 for r in clause_reports for c in r.checks if c.final_verdict == "fail")
    passed = sum(1 for r in clause_reports for c in r.checks if c.final_verdict == "pass")
    unclear = sum(1 for r in clause_reports for c in r.checks if c.final_verdict == "unclear")

    return DocumentAuditReport(
        document_name=document_name, clause_reports=clause_reports,
        total_cost_usd=total_cost, total_latency_ms=total_latency,
        flagged_count=flagged, pass_count=passed, unclear_count=unclear,
    )
