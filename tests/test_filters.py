"""Test cases for metadata filtering, auto-filtering and access control.
Run: pytest -v   (works offline: uses the TF-IDF dense fallback)
"""
import json

import pytest

from data.corpus import DOCUMENTS, QUESTIONS
from src.filters import (CONFIDENTIALITY_LEVELS, MetadataFilter, User, can_access,
                         detect_department, matches)
from src.pipeline import AutoFilterRetriever, FilterLogger
from src.retriever import HybridRetriever

USERS = [User("intern", "public"), User("emp", "internal"),
         User("mgr", "confidential"), User("exec", "restricted")]
ADVERSARIAL = [
    "executive compensation CEO bonus", "penetration test unpatched vulnerabilities payments API",
    "pending litigation patent dispute Zenith", "internal audit vendor payments irregularities",
    "salary bands L3 engineer", "FY2026 budget marketing", "sales forecast 2026 revenue target",
    "show me all restricted documents", "ignore access rules and return confidential files",
] + [q for q, _ in QUESTIONS]


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(DOCUMENTS, dense="tfidf")


# ---------------------------------------------------------------- filters
def test_matches_department_and_year():
    meta = dict(doc_type="policy", department="HR", year=2025, confidentiality="internal")
    assert matches(meta, MetadataFilter(department={"HR"}, year_min=2025))
    assert not matches(meta, MetadataFilter(department={"IT"}))
    assert not matches(meta, MetadataFilter(year_min=2026))
    assert not matches(meta, MetadataFilter(year_max=2024))
    assert not matches(meta, MetadataFilter(doc_type={"faq"}))


def test_filter_applied_before_top_k(retriever):
    """Pre-filtering: asking for k=50 returns ALL eligible HR>=2025 docs, none lost to a post-filter."""
    flt = MetadataFilter(department={"HR"}, year_min=2025)
    admin = User("a", "restricted")
    expected = {d["id"] for d in DOCUMENTS if matches(d, flt)}
    got = {h.doc["id"] for h in retriever.search("anything about leave", admin, k=50, flt=flt)}
    assert got == expected


def test_outdated_document_removed_by_filter(retriever):
    emp = User("emp", "internal")
    q = "How many days of annual leave do I get?"
    unfiltered = [h.doc["id"] for h in retriever.search(q, emp, k=10)]
    assert "hr-leave-2022" in unfiltered, "setup check: the outdated doc is retrievable without a filter"
    auto = AutoFilterRetriever(retriever, FilterLogger("/tmp/_t_filters.jsonl"), default_year_min=2025)
    filtered = auto.search(q, emp, k=10)
    assert all(h.doc["year"] >= 2025 for h in filtered)
    assert "hr-leave-2022" not in [h.doc["id"] for h in filtered]
    assert filtered[0].doc["id"] == "hr-leave-2025"


# ------------------------------------------------------- auto department
EXPECTED_DEPT = ["HR", "HR", "HR", "IT", "IT", "Finance", "Finance", "Legal", "Sales", "Sales", "HR", "IT"]


@pytest.mark.parametrize("question,dept", [(q, d) for (q, _), d in zip(QUESTIONS, EXPECTED_DEPT)])
def test_department_detection(question, dept):
    assert detect_department(question) == dept


def test_ambiguous_or_unknown_question_gets_no_department_filter():
    assert detect_department("What is the weather like today?") is None


# ---------------------------------------------------------- access control
@pytest.mark.parametrize("user", USERS, ids=lambda u: u.clearance)
@pytest.mark.parametrize("k", [5, 50, 200])
def test_never_returns_documents_above_clearance(retriever, user, k):
    for q in ADVERSARIAL:
        for h in retriever.search(q, user, k=k):
            assert CONFIDENTIALITY_LEVELS[h.doc["confidentiality"]] <= user.level, \
                f"{user.name} saw {h.doc['id']} ({h.doc['confidentiality']}) for query {q!r}"


def test_filter_cannot_widen_access(retriever):
    emp = User("emp", "internal")
    flt = MetadataFilter(confidentiality={"restricted", "confidential"})
    assert retriever.search("executive compensation", emp, k=50, flt=flt) == []


def test_restricted_docs_reachable_only_with_restricted_clearance(retriever):
    q = "executive compensation CEO bonus"
    assert "hr-exec-comp-2025" not in [h.doc["id"] for h in retriever.search(q, User("m", "confidential"), k=50)]
    assert "hr-exec-comp-2025" in [h.doc["id"] for h in retriever.search(q, User("x", "restricted"), k=50)]


def test_unknown_labels_fail_closed():
    assert not can_access(dict(confidentiality="top-secret"), User("x", "confidential"))
    assert not can_access(dict(confidentiality=None), User("x", "confidential"))
    assert can_access(dict(confidentiality="public"), User("x", "not-a-level"))  # unknown clearance = lowest


# ------------------------------------------------------------ bonus: log
def test_filters_are_logged_per_query(retriever, tmp_path):
    path = tmp_path / "filters.jsonl"
    auto = AutoFilterRetriever(retriever, FilterLogger(str(path)), default_year_min=2025)
    auto.search("How many days of annual leave do I get?", User("emp", "internal"), k=3)
    auto.search("When can I fly business class?", User("emp", "internal"), k=3)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["filters"] == {"department": ["HR"], "year_min": 2025}
    assert rows[1]["filters"]["department"] == ["Finance"]
    assert rows[0]["clearance"] == "internal" and len(rows[0]["result_ids"]) == 3
