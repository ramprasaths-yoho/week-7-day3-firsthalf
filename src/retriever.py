"""Hybrid retriever: BM25 + dense embeddings fused with Reciprocal Rank Fusion (RRF).

Filtering is applied BEFORE scoring (pre-filter), so top-k is always filled with
eligible documents instead of being thinned out by a post-filter.
Access control is mandatory: `search` needs a User and always applies can_access().
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .filters import MetadataFilter, User, can_access, matches

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "is", "are", "and", "or", "in", "on", "for", "do", "i",
         "we", "my", "can", "be", "by", "it", "what", "how", "when", "who", "does", "must"}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in corpus_tokens]
        self.len = np.array([len(d) for d in corpus_tokens], dtype=float)
        self.avg = self.len.mean() if len(self.len) else 0.0
        df = Counter(t for d in corpus_tokens for t in set(d))
        n = len(corpus_tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens: List[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in q_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


@dataclass
class Hit:
    doc: Dict
    score: float          # fusion score (retrieval) or cross-encoder score (after rerank)
    rank: int             # 1-based


class HybridRetriever:
    def __init__(self, docs: List[Dict], dense: str = "auto",
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2", rrf_k: int = 60):
        """dense: 'auto' (sentence-transformers, fall back to TF-IDF), 'st', or 'tfidf'."""
        self.docs = docs
        self.rrf_k = rrf_k
        self.bm25 = BM25([tokenize(d["text"]) for d in docs])
        self.dense_backend = self._init_dense(dense, model_name)

    # ---- dense side ---------------------------------------------------
    def _init_dense(self, mode: str, model_name: str) -> str:
        texts = [d["text"] for d in self.docs]
        if mode in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(model_name)
                self._emb = self._st.encode(texts, normalize_embeddings=True)
                return "sentence-transformers"
            except Exception as e:  # offline / not installed
                if mode == "st":
                    raise
                warnings.warn(f"sentence-transformers unavailable ({type(e).__name__}); "
                              f"falling back to TF-IDF dense scoring")
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._emb = self._tfidf.fit_transform(texts).toarray()
        return "tfidf"

    def _dense_scores(self, query: str) -> np.ndarray:
        if self.dense_backend == "sentence-transformers":
            q = self._st.encode([query], normalize_embeddings=True)[0]
        else:
            q = self._tfidf.transform([query]).toarray()[0]
        return self._emb @ q

    # ---- search -------------------------------------------------------
    def eligible_indices(self, user: User, flt: Optional[MetadataFilter]) -> List[int]:
        return [i for i, d in enumerate(self.docs) if can_access(d, user) and matches(d, flt)]

    def search(self, query: str, user: User, k: int = 50,
               flt: Optional[MetadataFilter] = None) -> List[Hit]:
        idx = self.eligible_indices(user, flt)          # access control + metadata filter
        if not idx:
            return []
        bm = self.bm25.scores(tokenize(query))[idx]
        de = self._dense_scores(query)[idx]
        fused = np.zeros(len(idx))
        for scores in (bm, de):
            order = np.argsort(-scores, kind="stable")
            for r, pos in enumerate(order, start=1):
                fused[pos] += 1.0 / (self.rrf_k + r)
        order = np.argsort(-fused, kind="stable")[:k]
        return [Hit(doc=self.docs[idx[p]], score=float(fused[p]), rank=r)
                for r, p in enumerate(order, start=1)]
