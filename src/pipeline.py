"""Auto-filtering retriever + per-query filter logging (bonus challenge)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import List, Optional

from .filters import MetadataFilter, User, auto_filter
from .retriever import Hit, HybridRetriever

DEFAULT_LOG = os.path.join(os.path.dirname(__file__), "..", "logs", "filters.jsonl")


class FilterLogger:
    def __init__(self, path: str = DEFAULT_LOG):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def log(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class AutoFilterRetriever:
    """question -> detect department (+ year) -> filter -> hybrid search -> log."""

    def __init__(self, retriever: HybridRetriever, logger: Optional[FilterLogger] = None,
                 default_year_min: Optional[int] = 2025, use_llm: bool = False):
        self.retriever = retriever
        self.logger = logger or FilterLogger()
        self.default_year_min = default_year_min
        self.use_llm = use_llm

    def search(self, question: str, user: User, k: int = 5,
               flt: Optional[MetadataFilter] = None, auto: bool = True) -> List[Hit]:
        applied = flt if flt is not None else (
            auto_filter(question, self.default_year_min, self.use_llm) if auto else MetadataFilter())
        hits = self.retriever.search(question, user, k=k, flt=applied)
        self.logger.log({
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "query": question,
            "user": user.name,
            "clearance": user.clearance,
            "auto_filter": flt is None and auto,
            "filters": applied.to_dict(),
            "n_results": len(hits),
            "result_ids": [h.doc["id"] for h in hits],
        })
        return hits
