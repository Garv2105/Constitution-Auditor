"""
Evaluation harness.

This is the project's "accuracy / F1 score" equivalent. For every golden
example we:
  1. Run the real pipeline (retrieval -> LLM check -> guardrail) exactly as
     it runs in production, against the specific expected article.
  2. Score verdict correctness AND whether the evidence citation is
     actually grounded (a "correct" verdict backed by a hallucinated quote
     is still a failure here).
  3. Report accuracy broken out by lexical_overlap bucket (zero / low /
     medium / high) -- the zero-overlap bucket is the direct evidence that
     retrieval + reasoning is doing real work, not string matching.
  4. Report precision/recall on the "fail" (flagged violation) class
     specifically, because in this domain a missed real violation (false
     negative) is a worse failure than a false alarm (false positive) --
     that asymmetry is called out explicitly rather than buried in a
     single accuracy number.

Run with:
    python eval/run_eval.py --mock          # no API key needed, deterministic
    python eval/run_eval.py                 # uses ANTHROPIC_API_KEY if set
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.llm_client import get_client
from src.agent.observability import Tracer
from src.guardrails.verify import verify_clause_check
from src.ingest.chunk import ClauseChunk, load_constitution
from src.retrieval.retriever import TfidfRetriever
from src.schemas import ClauseCheck


def load_golden_set(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_eval(mock: bool, trace_path: Path, provider: str = "anthropic", model: str = None) -> dict:
    articles = load_constitution(ROOT / "data" / "constitution_articles.json")
    article_by_id = {a.id: a for a in articles}
    retriever = TfidfRetriever(articles)
    client = get_client(mock=mock, provider=provider, model=model)
    golden = load_golden_set(ROOT / "eval" / "golden_set.jsonl")

    results = []
    tool_schema = {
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
    system_prompt = (
        "You are a constitutional-compliance analyst. Ground every verdict in "
        "exact verbatim substrings from the clause and article text given. "
        "Return verdict='unclear' rather than guessing."
    )

    with Tracer(trace_path, "eval_run") as tracer:
        for ex in golden:
            article = article_by_id[ex["expected_article_id"]]
            hits = retriever.search(ex["clause_text"], top_k=5)
            retrieved_ids = [h.article.id for h in hits]
            retrieval_hit = ex["expected_article_id"] in retrieved_ids

            prompt = (
                f"CLAUSE:\n{ex['clause_text']}\nARTICLE {article.number}\n\n"
                f"RULE_ID: {article.id}\nARTICLE TEXT: {article.text}"
            )
            resp = client.call_tool(system_prompt, prompt, "clause_check", tool_schema)
            tracer.log("eval_llm_call", example_id=ex["id"], raw=resp.parsed,
                       tokens_in=resp.tokens_in, tokens_out=resp.tokens_out)

            try:
                check = ClauseCheck(**resp.parsed)
                guardrail = verify_clause_check(check, ex["clause_text"], article.text)
                predicted = guardrail.final_verdict.value if hasattr(guardrail.final_verdict, "value") else guardrail.final_verdict
                grounded = guardrail.citation_verified and guardrail.article_citation_verified
            except Exception as e:
                predicted = "error"
                grounded = False
                tracer.log("eval_parse_error", example_id=ex["id"], error=str(e))

            results.append({
                "id": ex["id"],
                "expected": ex["expected_verdict"],
                "predicted": predicted,
                "correct": predicted == ex["expected_verdict"],
                "grounded": grounded,
                "retrieval_hit": retrieval_hit,
                "lexical_overlap": ex["lexical_overlap"],
            })

    return summarize(results)


def summarize(results: list) -> dict:
    n = len(results)
    accuracy = sum(r["correct"] for r in results) / n
    retrieval_recall = sum(r["retrieval_hit"] for r in results) / n
    grounded_rate = sum(r["grounded"] for r in results if r["predicted"] in ("pass", "fail")) / max(
        1, sum(1 for r in results if r["predicted"] in ("pass", "fail"))
    )

    by_overlap = defaultdict(list)
    for r in results:
        by_overlap[r["lexical_overlap"]].append(r["correct"])
    accuracy_by_overlap = {k: sum(v) / len(v) for k, v in by_overlap.items()}

    tp = sum(1 for r in results if r["expected"] == "fail" and r["predicted"] == "fail")
    fp = sum(1 for r in results if r["expected"] != "fail" and r["predicted"] == "fail")
    fn = sum(1 for r in results if r["expected"] == "fail" and r["predicted"] != "fail")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")

    return {
        "n": n,
        "accuracy": accuracy,
        "retrieval_recall_at_5": retrieval_recall,
        "citation_grounded_rate": grounded_rate,
        "accuracy_by_lexical_overlap": accuracy_by_overlap,
        "flagged_violation_precision": precision,
        "flagged_violation_recall": recall,
        "results": results,
    }


def write_report(summary: dict, out_path: Path) -> None:
    lines = [
        "# Eval Results\n",
        f"- Examples: {summary['n']}",
        f"- Overall verdict accuracy: {summary['accuracy']:.1%}",
        f"- Retrieval recall@5 (correct article in top-5): {summary['retrieval_recall_at_5']:.1%}",
        f"- Citation grounding rate (pass/fail verdicts backed by a real, verifiable quote): {summary['citation_grounded_rate']:.1%}",
        f"- Flagged-violation precision: {summary['flagged_violation_precision']:.1%}",
        f"- Flagged-violation recall: {summary['flagged_violation_recall']:.1%}  (this is the number that matters most -- missing a real violation is worse than a false alarm)",
        "\n## Accuracy by lexical overlap between clause and article\n",
        "| Overlap bucket | Accuracy | Why it matters |",
        "|---|---|---|",
    ]
    notes = {
        "zero": "Clause shares ~no words with the article it violates -- proves semantic retrieval+reasoning, not keyword matching.",
        "low": "Weak wording overlap, tests calibration.",
        "medium": "Some shared vocabulary.",
        "high": "Clause text closely echoes the article's own language.",
    }
    for bucket in ["zero", "low", "medium", "high"]:
        if bucket in summary["accuracy_by_lexical_overlap"]:
            lines.append(f"| {bucket} | {summary['accuracy_by_lexical_overlap'][bucket]:.1%} | {notes[bucket]} |")

    lines.append("\n## Per-example results\n")
    lines.append("| ID | Expected | Predicted | Correct | Grounded | Overlap |")
    lines.append("|---|---|---|---|---|---|")
    for r in summary["results"]:
        lines.append(
            f"| {r['id']} | {r['expected']} | {r['predicted']} | "
            f"{'✅' if r['correct'] else '❌'} | {'✅' if r['grounded'] else '—'} | {r['lexical_overlap']} |"
        )
    out_path.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use the deterministic mock LLM client (no API key needed)")
    parser.add_argument("--provider", choices=["anthropic", "groq", "mock"], default="anthropic",
                         help="Which LLM backend to use (default: anthropic)")
    parser.add_argument("--model", type=str, default=None, help="Override the default model for the chosen provider")
    args = parser.parse_args()

    trace_path = ROOT / "traces" / "eval_trace.jsonl"
    summary = run_eval(mock=args.mock, trace_path=trace_path, provider=args.provider, model=args.model)
    write_report(summary, ROOT / "eval" / "results.md")

    print(f"Accuracy: {summary['accuracy']:.1%}  |  "
          f"Flagged-violation recall: {summary['flagged_violation_recall']:.1%}  |  "
          f"Citation grounded rate: {summary['citation_grounded_rate']:.1%}")
    print(f"Full report written to eval/results.md")
    print(f"Trace written to {trace_path}")
