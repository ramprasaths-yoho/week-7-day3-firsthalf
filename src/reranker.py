"""Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)."""
from __future__ import annotations

from typing import List

from .retriever import Hit, tokenize

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.name = model_name

    def rerank(self, query: str, hits: List[Hit], top_k: int = 5) -> List[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.doc["text"]) for h in hits], batch_size=64)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))[:top_k]
        return [Hit(doc=hits[i].doc, score=float(scores[i]), rank=r)
                for r, i in enumerate(order, start=1)]


class OverlapReranker:
    """OFFLINE STAND-IN ONLY (used with --demo-offline when the HuggingFace model
    cannot be downloaded). It is NOT a cross-encoder; its numbers are not the
    numbers you should report."""

    name = "offline-overlap-standin"

    def rerank(self, query: str, hits: List[Hit], top_k: int = 5) -> List[Hit]:
        q = tokenize(query)
        qset = set(q)

        def score(text: str) -> float:
            t = tokenize(text)
            overlap = len(qset & set(t)) / (len(qset) or 1)
            bigrams = {(a, b) for a, b in zip(q, q[1:])} & {(a, b) for a, b in zip(t, t[1:])}
            return overlap + 0.5 * len(bigrams)

        scores = [score(h.doc["text"]) for h in hits]
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:top_k]
        return [Hit(doc=hits[i].doc, score=scores[i], rank=r) for r, i in enumerate(order, start=1)]
