"""
CLI entrypoint.

    python run_audit.py sample_docs/draft_municipal_safety_bill.txt --mock
    python run_audit.py sample_docs/draft_municipal_safety_bill.txt          # real API

Prints a per-clause verdict table plus the cost/latency summary, and writes
a full JSONL trace to traces/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent.audit_agent import audit_document
from src.agent.llm_client import get_client
from src.ingest.chunk import chunk_document, load_constitution
from src.retrieval.retriever import TfidfRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("document", type=str, help="Path to a draft bill/policy .txt file")
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock LLM (no API key needed)")
    parser.add_argument("--provider", choices=["anthropic", "groq", "mock"], default="anthropic",
                         help="Which LLM backend to use (default: anthropic)")
    parser.add_argument("--model", type=str, default=None, help="Override the default model for the chosen provider")
    args = parser.parse_args()

    doc_path = Path(args.document)
    document_name = doc_path.stem
    text = doc_path.read_text()

    articles = load_constitution(ROOT / "data" / "constitution_articles.json")
    retriever = TfidfRetriever(articles)
    client = get_client(mock=args.mock, provider=args.provider, model=args.model)
    clauses = chunk_document(text, document_name)

    trace_path = ROOT / "traces" / f"{document_name}_{int(time.time())}.jsonl"
    print(f"Auditing {len(clauses)} clauses from '{doc_path.name}' "
          f"using {client.__class__.__name__}...\n")

    report = audit_document(document_name, clauses, retriever, client, str(trace_path))

    print(f"{'ID':<28} {'VERDICT(S)':<40} {'ARTICLE(S)'}")
    print("-" * 90)
    for cr in report.clause_reports:
        verdicts = ", ".join(f"{c.rule_id}:{getattr(c.final_verdict, 'value', c.final_verdict)}" for c in cr.checks) or "no relevant articles retrieved"
        preview = cr.clause_text[:38].replace("\n", " ")
        print(f"{cr.clause_id:<28} {verdicts:<40}")
        print(f"    \"{preview}...\"")
        for c in cr.checks:
            if c.downgraded_reason:
                print(f"    ⚠ guardrail downgraded {c.rule_id}: {c.downgraded_reason}")

    print("\n" + "=" * 90)
    print(f"Flagged (fail): {report.flagged_count}   Pass: {report.pass_count}   Unclear: {report.unclear_count}")
    print(f"Estimated cost: ${report.total_cost_usd:.4f}   Total latency: {report.total_latency_ms:.0f} ms")
    print(f"Trace written to: {trace_path}")


if __name__ == "__main__":
    main()
