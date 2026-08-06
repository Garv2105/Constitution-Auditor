"""
Guardrails.

The single non-negotiable rule of this project: a verdict is only as
trustworthy as the evidence behind it. So every LLM-produced ClauseCheck
passes through this module before it's allowed into a report, and:

  1. `evidence_quote` must be found in the draft clause text (fuzzy match,
     to tolerate minor whitespace/punctuation differences from copy-paste,
     but NOT to tolerate the model paraphrasing or inventing text).
  2. `article_text_cited` must be found in the actual constitutional
     article text that was retrieved -- this is what stops the model from
     citing an article it never actually read, or misremembering what an
     article says.
  3. If either check fails, the verdict is force-downgraded to "unclear"
     regardless of what the model claimed, and the reason is recorded so
     it shows up in the trace.

This is deliberately conservative: false "unclear" (a missed real
violation that gets kicked to human review) is a much safer failure mode
than false "fail" or false "pass" backed by a hallucinated quote.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Optional

from src.schemas import ClauseCheck, GuardrailResult, Verdict

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize(s: str) -> str:
    return _WHITESPACE_RE.sub(" ", s).strip().lower()


def _fuzzy_contains(haystack: str, needle: str, threshold: float = 0.85) -> bool:
    """
    True if `needle` appears in `haystack` either verbatim (after
    whitespace normalization) or as a very close near-match (handles minor
    OCR/copy noise) using a sliding-window ratio check. This is
    intentionally strict -- it is NOT a semantic-similarity check; a
    paraphrase should fail this.
    """
    if not needle.strip():
        return False
    h, n = _normalize(haystack), _normalize(needle)
    if n in h:
        return True
    if len(n) < 8:
        return False  # too short for a reliable fuzzy match, require exact
    window = len(n)
    step = max(1, window // 4)
    best = 0.0
    for i in range(0, max(1, len(h) - window + 1), step):
        seg = h[i : i + window]
        ratio = difflib.SequenceMatcher(None, seg, n).ratio()
        best = max(best, ratio)
        if best >= threshold:
            return True
    return best >= threshold


def verify_clause_check(
    check: ClauseCheck,
    clause_source_text: str,
    article_source_text: str,
) -> GuardrailResult:
    citation_ok = True
    article_ok = True
    reason: Optional[str] = None

    if check.verdict in (Verdict.PASS, Verdict.FAIL):
        citation_ok = _fuzzy_contains(clause_source_text, check.evidence_quote)
        article_ok = _fuzzy_contains(article_source_text, check.article_text_cited)

    final_verdict = check.verdict
    if check.verdict in (Verdict.PASS, Verdict.FAIL) and not (citation_ok and article_ok):
        final_verdict = Verdict.UNCLEAR
        missing = []
        if not citation_ok:
            missing.append("evidence_quote not found in source clause")
        if not article_ok:
            missing.append("article_text_cited not found in retrieved article")
        reason = "; ".join(missing)

    return GuardrailResult(
        rule_id=check.rule_id,
        citation_verified=citation_ok,
        article_citation_verified=article_ok,
        final_verdict=final_verdict,
        downgraded_reason=reason,
    )


# --- Input guardrails -------------------------------------------------

_INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"disregard (the )?(system|above) prompt",
    r"you are now",
    r"pretend (you are|to be)",
    r"reveal your (system prompt|instructions)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def check_prompt_injection(clause_text: str) -> Optional[str]:
    """Cheap pre-filter for obvious prompt-injection strings embedded in an
    uploaded document (a real attack vector for document-auditing agents:
    a bill drafter -- or an adversarial test file -- could embed
    instructions meant for the LLM inside the 'legal text')."""
    if _INJECTION_RE.search(clause_text):
        return "Clause text contains a suspected prompt-injection pattern and was not sent to the model as trusted instruction text."
    return None
