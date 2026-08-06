"""
Observability / LLMOps.

Every meaningful step of the pipeline (retrieval, LLM call, guardrail
check, final verdict) is appended as one JSON line to a trace file. This
is deliberately simple (no external service required to run the project)
but the schema is exactly what you'd feed into Langfuse/Phoenix/Arize if
you wired one up -- see README for the swap-in note.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class TraceEvent:
    trace_id: str
    span: str
    timestamp: float
    data: Dict[str, Any]


class Tracer:
    def __init__(self, out_path: str | Path, document_name: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_id = f"{document_name}-{uuid.uuid4().hex[:8]}"
        self._fh = open(self.out_path, "a")

    def log(self, span: str, **data: Any) -> None:
        event = TraceEvent(trace_id=self.trace_id, span=span, timestamp=time.time(), data=data)
        self._fh.write(json.dumps(asdict(event), default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
