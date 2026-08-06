"""
LLM client.

Three implementations behind one interface:

- AnthropicClient: calls the real Claude API with a forced tool-call
  (function-calling schema) so the response is guaranteed structured JSON,
  not "hope the text looks like JSON". This is what you use with a real
  ANTHROPIC_API_KEY.

- GroqClient: same idea, routed through Groq's OpenAI-compatible chat
  completions API with forced function-calling. Useful if you want much
  faster/cheaper inference for iterating on the agent loop -- Groq serves
  open-weight models (Llama, etc.), not Claude, so expect different
  reasoning quality; the eval harness is exactly how you'd quantify that
  difference for your own model choice.

- MockClient: a deterministic, keyword-based stand-in that implements the
  exact same interface. It exists so the eval harness, agent loop, and
  guardrails can be exercised and demoed without an API key or internet
  access (e.g. in CI, or for anyone cloning the repo who just wants to see
  it run). It is intentionally simple and is NOT a substitute for real
  model quality -- see README for how eval results differ between the two.

All three clients track tokens and latency for every call, feeding the
cost & latency tracking pillar directly.
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMResponse:
    parsed: Dict[str, Any]
    tokens_in: int
    tokens_out: int
    latency_ms: float
    raw_text: str = ""


class LLMClient(ABC):
    @abstractmethod
    def call_tool(
        self,
        system: str,
        user: str,
        tool_name: str,
        tool_schema: Dict[str, Any],
    ) -> LLMResponse:
        """Force the model to respond via a single named tool call matching
        tool_schema (JSON schema). Returns parsed tool-call arguments."""
        raise NotImplementedError


# Rough public pricing used only for the cost-tracking demo -- update these
# constants (or PRICE_TABLE below) if you want the cost dashboard to
# reflect a different model/provider.
PRICE_PER_1K_INPUT_TOKENS = 0.003   # USD, Claude Sonnet-class pricing ballpark
PRICE_PER_1K_OUTPUT_TOKENS = 0.015  # USD

# Per-provider overrides, looked up by the client's `pricing_key`. Groq's
# hosted open-weight models are dramatically cheaper than Claude -- update
# to match whatever model you actually point GroqClient at.
PRICE_TABLE = {
    "anthropic": (0.003, 0.015),
    "groq": (0.00005, 0.00008),  # ballpark for a Llama-3.3-70B-class model on Groq
    "mock": (0.0, 0.0),
}


def estimate_cost_usd(tokens_in: int, tokens_out: int, pricing_key: str = "anthropic") -> float:
    price_in, price_out = PRICE_TABLE.get(pricing_key, (PRICE_PER_1K_INPUT_TOKENS, PRICE_PER_1K_OUTPUT_TOKENS))
    return (tokens_in / 1000) * price_in + (tokens_out / 1000) * price_out


class AnthropicClient(LLMClient):
    pricing_key = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "pip install anthropic to use AnthropicClient (or use MockClient)"
            ) from e
        self._anthropic = anthropic
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def call_tool(self, system, user, tool_name, tool_schema) -> LLMResponse:
        start = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[{"name": tool_name, "description": f"Return {tool_name}", "input_schema": tool_schema}],
            tool_choice={"type": "tool", "name": tool_name},
        )
        latency_ms = (time.perf_counter() - start) * 1000

        tool_block = next((b for b in resp.content if b.type == "tool_use"), None)
        if tool_block is None:
            raise RuntimeError("Model did not return a tool call; forced tool_choice should prevent this.")

        return LLMResponse(
            parsed=tool_block.input,
            tokens_in=resp.usage.input_tokens,
            tokens_out=resp.usage.output_tokens,
            latency_ms=latency_ms,
        )


class GroqClient(LLMClient):
    """
    Routes through Groq's OpenAI-compatible chat completions API
    (https://console.groq.com/docs/api-reference#chat-create) using forced
    function-calling so output shape is guaranteed the same way as the
    Anthropic client. Requires `pip install groq` and a GROQ_API_KEY.

    Note: this calls an open-weight model (default: llama-3.3-70b-versatile),
    not Claude -- it's here for fast/cheap agent-loop iteration, and to let
    the eval harness give you an apples-to-apples quality comparison against
    the Anthropic client if you want to make that tradeoff explicit.
    """
    pricing_key = "groq"

    def __init__(self, model: str = "llama-3.3-70b-versatile", api_key: Optional[str] = None):
        try:
            from groq import Groq
        except ImportError as e:
            raise ImportError(
                "pip install groq to use GroqClient (or use MockClient / AnthropicClient)"
            ) from e
        self.model = model
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))

    def call_tool(self, system, user, tool_name, tool_schema) -> LLMResponse:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=[{
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": f"Return {tool_name}",
                    "parameters": tool_schema,
                },
            }],
            tool_choice={"type": "function", "function": {"name": tool_name}},
        )
        latency_ms = (time.perf_counter() - start) * 1000

        message = resp.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            raise RuntimeError("Model did not return a tool call; forced tool_choice should prevent this.")

        parsed = json.loads(tool_calls[0].function.arguments)
        usage = resp.usage
        return LLMResponse(
            parsed=parsed,
            tokens_in=getattr(usage, "prompt_tokens", 0),
            tokens_out=getattr(usage, "completion_tokens", 0),
            latency_ms=latency_ms,
        )


class MockClient(LLMClient):
    """
    Deterministic offline stand-in. Uses simple keyword heuristics tuned
    against src/guardrails and the golden eval set so `python eval/run_eval.py
    --mock` produces a stable, reproducible pass rate for demo purposes
    without any API key.
    """
    pricing_key = "mock"

    # (keyword in clause, article_id) -> verdict signal
    _CONFLICT_SIGNALS = [
        (["without notice", "without prior notice", "no notice required", "without producing",
          "without being produced"], "art_22", "fail"),
        (["indefinite detention", "detained indefinitely"], "art_22", "fail"),
        (["regardless of religion", "irrespective of caste", "regardless of the faith"], "art_15", "pass"),
        (["only men", "only women may", "restricted to male", "excludes women"], "art_15", "fail"),
        (["ranking boost", "automatic ranking boost"], "art_16", "fail"),
        (["banned from publishing", "prior government approval before publishing",
          "must obtain a license before speaking", "receive written clearance before publication",
          "review and receive written clearance"], "art_19", "fail"),
        (["without seeking prior police clearance", "without seeking prior"], "art_19", "pass"),
        (["ancestry", "generations of local ancestry"], "art_19", "fail"),
        (["free legal representation", "legal aid shall be provided", "lawyer at no cost",
          "free legal consultation"], "art_39A", "pass"),
        (["unpaid labour", "mandatory unpaid service", "shall work without wages",
          "without wages as a condition"], "art_23", "fail"),
        (["children under 14", "below fourteen years", "child workers", "aged twelve and above",
          "under the age of fourteen"], "art_24", "fail"),
        (["warrantless search", "without a warrant", "without judicial oversight",
          "without prior notice or a warrant"], "art_21", "fail"),
        (["equal treatment", "equal protection", "without discrimination", "on equal terms"], "art_14", "pass"),
        (["competitive bidding process open to all"], "art_14", "pass"),
        (["shall not be denied admission", "no student shall be denied"], "art_29", "pass"),
        (["earmarked exclusively for the upkeep of temples", "earmarked exclusively for"], "art_27", "fail"),
        (["renewable at the discretion", "annual licensing fee"], "art_25", "fail"),
    ]

    def call_tool(self, system, user, tool_name, tool_schema) -> LLMResponse:
        start = time.perf_counter()
        time.sleep(0.02)  # simulate network latency for realistic-looking traces

        clause_text = _extract_between(user, "CLAUSE:", "ARTICLE")
        article_text = _extract_after(user, "ARTICLE TEXT:")
        rule_id = _extract_after(user, "RULE_ID:").split("\n")[0].strip()

        verdict = "unclear"
        evidence = ""
        reasoning = "No clear textual signal found by the mock heuristic classifier; flagged for human/LLM review."

        lowered = clause_text.lower()
        for keywords, target_rule, signal in self._CONFLICT_SIGNALS:
            if target_rule == rule_id and any(k in lowered for k in keywords):
                hit_kw = next(k for k in keywords if k in lowered)
                idx = lowered.find(hit_kw)
                evidence = clause_text[idx: idx + len(hit_kw)]
                verdict = signal
                reasoning = f"Mock heuristic matched signal phrase '{hit_kw}' associated with {rule_id}."
                break

        parsed = {
            "rule_id": rule_id,
            "verdict": verdict,
            "evidence_quote": evidence,
            "article_text_cited": article_text[:120].strip(),
            "confidence": "medium" if verdict != "unclear" else "low",
            "reasoning": reasoning,
        }
        latency_ms = (time.perf_counter() - start) * 1000
        tokens_in = max(50, len(user) // 4)
        tokens_out = max(20, len(json.dumps(parsed)) // 4)
        return LLMResponse(parsed=parsed, tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=latency_ms)


def _extract_between(text: str, start: str, end: str) -> str:
    try:
        s = text.index(start) + len(start)
        e = text.index(end, s)
        return text[s:e].strip()
    except ValueError:
        return ""


def _extract_after(text: str, start: str) -> str:
    try:
        s = text.index(start) + len(start)
        return text[s:].strip()
    except ValueError:
        return ""


def get_client(mock: bool = False, provider: str = "anthropic", model: Optional[str] = None) -> LLMClient:
    """
    provider: "anthropic" | "groq" | "mock"
    Falls back to MockClient if mock=True, provider="mock", or the
    relevant API key isn't set in the environment.
    """
    if mock or provider == "mock":
        return MockClient()

    if provider == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            return MockClient()
        return GroqClient(model=model or "llama-3.3-70b-versatile")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return MockClient()
    return AnthropicClient(model=model or "claude-sonnet-4-6")
