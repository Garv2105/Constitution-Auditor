"""
Retrieval infrastructure.

Two-stage design, deliberately mirroring how production RAG systems work:

  Stage 1 (cast a wide net): TF-IDF cosine similarity over all articles.
  Cheap, deterministic, no API key or internet needed -- runs anywhere.
  It's a legitimate baseline sparse retriever, not a toy.

  Stage 2 (rerank): the LLM re-scores the top-k candidates for genuine
  semantic relevance to the clause being audited. This is the step that
  catches cases with near-zero lexical overlap between the draft clause and
  the constitutional article it actually conflicts with (see
  eval/golden_set.jsonl for cases that are impossible to pass on TF-IDF
  score alone) -- that's the whole point of having a rerank stage instead
  of just taking the top TF-IDF hits at face value.

Swap-in note: TF-IDF is used as the default Stage-1 retriever because it
needs no external embedding API and no internet access, which keeps this
project runnable offline / in CI. Swapping in a real embedding model
(OpenAI text-embedding-3-small, Voyage, etc.) is a ~10 line change --
see `EmbeddingRetriever` stub at the bottom -- and would improve Stage-1
recall on paraphrased queries. That tradeoff is intentional and documented
in the README.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ingest.chunk import ArticleChunk


@dataclass
class RetrievalHit:
    article: ArticleChunk
    score: float


class TfidfRetriever:
    def __init__(self, articles: List[ArticleChunk]):
        self.articles = articles
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        corpus = [a.full_text for a in articles]
        self._matrix = self._vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        ranked = sorted(zip(self.articles, sims), key=lambda x: x[1], reverse=True)
        return [RetrievalHit(article=a, score=float(s)) for a, s in ranked[:top_k]]


class EmbeddingRetriever:
    """
    Stub showing how to swap in a real embedding model instead of TF-IDF.
    Not wired up by default (would require an API key + internet at
    ingest time); left here to show the extension point explicitly.
    """
    def __init__(self, articles: List[ArticleChunk], embed_fn):
        self.articles = articles
        self.embed_fn = embed_fn
        self._vectors = [embed_fn(a.full_text) for a in articles]

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        import numpy as np
        q = np.array(self.embed_fn(query))
        sims = [
            float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-9))
            for v in self._vectors
        ]
        ranked = sorted(zip(self.articles, sims), key=lambda x: x[1], reverse=True)
        return [RetrievalHit(article=a, score=s) for a, s in ranked[:top_k]]
