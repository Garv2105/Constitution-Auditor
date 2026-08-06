# Constitution Auditor

An agentic AI system that audits draft bills and policy clauses against the **Fundamental Rights (Part III)** of the **Indian Constitution**, flagging likely conflicts with grounded, citation-backed evidence — or explicitly saying "unclear" rather than guessing.

Point it at a draft law, get back a clause-by-clause report: which provisions likely conflict with which constitutional articles, backed by an exact quote from both texts — never a bare assertion.

```
$ python run_audit.py sample_docs/draft_municipal_safety_bill.txt --mock

ID                             VERDICT(S)                    
--------------------------------------------------------------
...clause_1  art_22:fail
    "Any individual detained on suspicion o..."
...clause_5  art_19:fail
    "Independent journalists and bloggers c..."
...clause_8  art_24:fail
    "No child under the age of fourteen sha..."

Flagged (fail): 3   Pass: 2   Unclear: 17
Estimated cost: $0.0398   Total latency: 473 ms
```

## Why this exists

Anyone can wrap a prompt around "does this clause violate the constitution?" That's a demo, not a system. This project exists to show the difference: an evaluation harness with a scored golden set, structured output enforcement, real retrieval infrastructure, an agent loop with explicit stop conditions, cost/latency tracking, grounding guardrails, and full observability. See [`eval/results.md`](eval/results.md) for the numbers.

**This is a decision-support tool, not a legal-judgment oracle.** It flags *potential* conflicts for human review. It does not, and cannot, rule on constitutionality — that's a judicial function. Treating this as authoritative would itself be a failure of the "guardrails" pillar this project is trying to demonstrate.

## Architecture

```
draft bill (.txt) ──chunk by clause──┐
                                      │
Constitution (Part III, 26 articles) ─┴─► TF-IDF retrieval (top-3 candidate articles)
        [data/constitution_articles.json]        │
                                                   ▼
                                    LLM structured check (forced tool-call)
                                    "does this clause conflict with/satisfy
                                     this specific article?"
                                                   │
                                                   ▼
                                    Guardrail: verify evidence_quote is a
                                    real substring of the clause, and
                                    article_text_cited is a real substring
                                    of the article. Verdict downgraded to
                                    "unclear" if either fails.
                                                   │
                                                   ▼
                                    unclear + borderline retrieval score?
                                    ──► one cross-reference hop (re-query
                                        with the article's own title/text)
                                                   │
                                                   ▼
                                    JSONL trace + cost/latency + final report
```

## How this maps to the seven "what replaces training" pillars

| Pillar | Where |
|---|---|
| **Evaluation harness** | `eval/golden_set.jsonl` (15 hand-written cases) + `eval/run_eval.py`. Scores verdict accuracy, citation grounding, retrieval recall@5, and — critically — accuracy broken out by lexical overlap between clause and article. |
| **Structured output enforcement** | `src/schemas.py` — every LLM response is forced through a Pydantic model via Anthropic tool-calling (`tool_choice={"type": "tool", ...}`), not parsed from free text. |
| **Retrieval infrastructure** | `src/retrieval/retriever.py` — TF-IDF sparse retrieval over the 26 constitutional articles (chunked by article — the law's own atomic unit), with an `EmbeddingRetriever` swap-in stub for a real embedding model. |
| **Agent loop design** | `src/agent/audit_agent.py` — retrieve → check → guardrail → conditional cross-reference hop (capped at 2), with explicit stop conditions (`hop_eligible()`) and retry-once-then-fail-safe handling for malformed model output. |
| **Cost & latency tracking** | Every LLM call records `tokens_in`/`tokens_out`/`latency_ms`; `estimate_cost_usd()` rolls this up per clause and per document (see the CLI output above). |
| **Guardrails** | `src/guardrails/verify.py` — the core of this project. No "pass"/"fail" verdict survives unless its evidence quote is a real, findable substring of the source text. Also includes an input-side prompt-injection filter for text embedded in uploaded documents. |
| **Observability** | `src/agent/observability.py` — every retrieval, LLM call, guardrail decision, and hop is logged as one JSON line to `traces/`. See `traces/eval_trace.jsonl` after running the eval harness. |

## The zero-lexical-overlap test (why this isn't a keyword matcher)

A third of the golden set is deliberately built so the draft clause shares **no words** with the constitutional article it actually conflicts with — e.g. a clause about mandatory pre-publication review of blog posts, checked against Article 19 (freedom of speech), contains none of the words "speech," "expression," or "press." A regex/keyword system fails this by construction. The harness reports accuracy broken out by overlap bucket specifically so this isn't hidden inside one aggregate number.

Run `python eval/run_eval.py --mock` and look at the `zero` row in `eval/results.md`: the bundled mock client (a dumb keyword matcher, used only so the harness runs without an API key) scores far worse there than on high-overlap cases — and correctly reports "unclear" instead of guessing wrong. That gap is the empirical argument for why the real semantic model matters; run the same command with `ANTHROPIC_API_KEY` set and without `--mock` to see it close.

## Running it

Three interchangeable LLM backends, all behind the same `LLMClient` interface (`src/agent/llm_client.py`):

| `--provider` | Needs | Notes |
|---|---|---|
| `mock` (or `--mock`) | nothing | deterministic keyword heuristic, offline, for demoing the pipeline shape |
| `anthropic` (default) | `ANTHROPIC_API_KEY` | real Claude reasoning via forced tool-calling |
| `groq` | `GROQ_API_KEY` | fast/cheap open-weight model (default `llama-3.3-70b-versatile`) via forced function-calling on Groq's OpenAI-compatible API |

```bash
pip install -r requirements.txt

# No API key needed — deterministic mock client, good for a quick look at the pipeline
python eval/run_eval.py --mock
python run_audit.py sample_docs/draft_municipal_safety_bill.txt --mock

# With a real Anthropic API key — real semantic reasoning
export ANTHROPIC_API_KEY=sk-...
python eval/run_eval.py
python run_audit.py sample_docs/draft_municipal_safety_bill.txt

# With Groq instead (fast + cheap, different model family)
export GROQ_API_KEY=gsk-...
python eval/run_eval.py --provider groq
python run_audit.py sample_docs/draft_municipal_safety_bill.txt --provider groq

# Guardrail unit tests
python tests/test_guardrails.py
```

Switching `--provider` is also how you'd produce a real quality/cost/latency comparison table across model families using the same eval harness -- a good thing to actually run and paste into your README before putting this on your CV, since "I benchmarked Claude vs. an open-weight model on the same golden set" is a much stronger line than just listing the feature.

## Honest limitations

- **Coverage**: only Part III (Fundamental Rights) plus a handful of Part IV directive principles are in `data/constitution_articles.json` — not the full Constitution. Extending coverage is a data-entry task, not an architecture change.
- **Retrieval**: TF-IDF is the default Stage-1 retriever specifically so this repo runs offline with no external embedding API. It has weaker recall than a real embedding model on heavily paraphrased queries; `EmbeddingRetriever` in `src/retrieval/retriever.py` is the documented swap-in point.
- **Not a legal opinion**: verdicts are model outputs, not adjudications. The report is meant to route clauses to a human reviewer faster, not replace one.
- **Mock client**: exists only for offline demoing and CI; its accuracy on the zero-overlap bucket is expected to be poor by design (see above) and should not be read as the model's real capability.

## Data source

Constitutional text: *The Constitution of India* (as on 9th December 2020), Government of India, Ministry of Law and Justice, Legislative Department — [indiacode.nic.in](https://www.indiacode.nic.in/bitstream/123456789/16124/1/the_constitution_of_india.pdf). `sample_docs/` contains an original, fictional draft bill written for this demo — not a real piece of legislation.

## Repo layout

```
constitution-auditor/
├── README.md
├── requirements.txt
├── run_audit.py              # CLI: audit a document end-to-end
├── data/
│   └── constitution_articles.json
├── src/
│   ├── schemas.py             # Pydantic structured-output models
│   ├── ingest/chunk.py        # article + clause chunking
│   ├── retrieval/retriever.py # TF-IDF retriever + embedding swap-in stub
│   ├── agent/
│   │   ├── llm_client.py      # Anthropic client + deterministic mock client
│   │   ├── audit_agent.py     # retrieve -> check -> guardrail -> hop loop
│   │   └── observability.py   # JSONL tracer
│   └── guardrails/verify.py   # evidence grounding + prompt-injection filter
├── eval/
│   ├── golden_set.jsonl
│   ├── run_eval.py
│   └── results.md              # generated
├── sample_docs/
│   └── draft_municipal_safety_bill.txt
├── tests/
│   └── test_guardrails.py
└── traces/                     # generated JSONL traces
```
