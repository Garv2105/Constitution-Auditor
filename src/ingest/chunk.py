"""
Ingestion / chunking.

Two different chunking strategies live here on purpose, because the two
document types have different natural units:

- The Constitution is chunked by ARTICLE (the law's own atomic unit -- each
  article is one legal rule, so splitting mid-article would sever meaning).
- Draft bills / policies are chunked by CLAUSE (numbered sub-sections,
  falling back to paragraph splits for unstructured text), because that's
  the unit a reviewer actually needs a verdict on.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class ArticleChunk:
    id: str
    number: str
    part: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """Text used for embedding / retrieval -- title folded in so a query
        like 'freedom of speech' matches even if the clause never uses the
        word 'article'."""
        return f"Article {self.number} ({self.title}): {self.text}"


@dataclass
class ClauseChunk:
    id: str
    text: str
    source_document: str


def load_constitution(path: str | Path) -> List[ArticleChunk]:
    data = json.loads(Path(path).read_text())
    return [
        ArticleChunk(
            id=a["id"], number=a["number"], part=a["part"],
            title=a["title"], text=a["text"],
        )
        for a in data["articles"]
    ]


_CLAUSE_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:Section|Clause|Article)?\s*\d+[.)]\s+",
    re.IGNORECASE,
)


def chunk_document(text: str, document_name: str) -> List[ClauseChunk]:
    """
    Split a draft bill/policy into clause-sized chunks.

    Strategy: try numbered-section splitting first (the common case for
    legal drafting). If that yields only one chunk (unstructured prose),
    fall back to paragraph splitting so short policy memos still get
    checked clause-by-clause instead of as one giant blob.
    """
    text = text.strip()
    parts = _CLAUSE_SPLIT_RE.split(text)
    parts = [p.strip() for p in parts if p.strip()]

    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Drop a leading title/header line (all-caps, short, no sentence-ending
    # punctuation) that numbered-section splitting sometimes leaves as a
    # spurious first "clause" -- it isn't operative legal text.
    if parts and len(parts[0]) < 120 and parts[0].isupper() and not parts[0].rstrip().endswith((".", ";")):
        parts = parts[1:]

    return [
        ClauseChunk(id=f"{document_name}::clause_{i+1}", text=p, source_document=document_name)
        for i, p in enumerate(parts)
    ]
