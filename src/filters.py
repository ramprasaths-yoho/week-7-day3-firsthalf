"""Metadata filters, access control and automatic department detection."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, Optional, Set

# ------------------------------------------------------------------ access
CONFIDENTIALITY_LEVELS: Dict[str, int] = {
    "public": 0, "internal": 1, "confidential": 2, "restricted": 3,
}
_UNKNOWN_LEVEL = 99  # fail closed: an unlabelled/unknown document is treated as top secret


def level_of(label: Optional[str]) -> int:
    return CONFIDENTIALITY_LEVELS.get((label or "").lower(), _UNKNOWN_LEVEL)


@dataclass(frozen=True)
class User:
    name: str
    clearance: str = "public"  # highest confidentiality label this user may read

    @property
    def level(self) -> int:
        # unknown clearance label -> lowest level (fail closed)
        return CONFIDENTIALITY_LEVELS.get(self.clearance.lower(), 0)


def can_access(doc_meta: Dict, user: User) -> bool:
    """Hard access rule: document level must be <= user level."""
    return level_of(doc_meta.get("confidentiality")) <= user.level


# ------------------------------------------------------------------ filter
@dataclass
class MetadataFilter:
    """All fields optional; None = no constraint on that field."""
    doc_type: Optional[Set[str]] = None
    department: Optional[Set[str]] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    confidentiality: Optional[Set[str]] = None  # can only NARROW access, never widen it

    def is_empty(self) -> bool:
        return all(v is None for v in asdict(self).values())

    def to_dict(self) -> Dict:
        d = {}
        for k, v in asdict(self).items():
            if v is not None:
                d[k] = sorted(v) if isinstance(v, (set, frozenset)) else v
        return d


def matches(doc_meta: Dict, flt: Optional[MetadataFilter]) -> bool:
    if flt is None:
        return True
    if flt.doc_type is not None and doc_meta["doc_type"] not in flt.doc_type:
        return False
    if flt.department is not None and doc_meta["department"] not in flt.department:
        return False
    if flt.year_min is not None and doc_meta["year"] < flt.year_min:
        return False
    if flt.year_max is not None and doc_meta["year"] > flt.year_max:
        return False
    if flt.confidentiality is not None and doc_meta["confidentiality"] not in flt.confidentiality:
        return False
    return True


# ------------------------------------------------------- department detection
DEPARTMENT_KEYWORDS: Dict[str, Iterable[str]] = {
    "HR": ["leave", "vacation", "holiday", "salary", "maternity", "paternity", "parental",
           "probation", "performance review", "appraisal", "work from home", "remote",
           "onboarding", "employee", "bonus", "compensation"],
    "IT": ["password", "vpn", "laptop", "security", "breach", "mfa", "helpdesk", "software",
           "wifi", "incident", "vulnerabilit", "server", "email"],
    "Finance": ["expense", "reimburs", "budget", "invoice", "travel", "audit", "payroll",
                "fly", "flight", "business class", "receipt", "tax"],
    "Legal": ["nda", "contract", "litigation", "lawsuit", "gdpr", "privacy", "compliance",
              "retention", "patent", "trademark", "licen"],
    "Sales": ["discount", "commission", "pricing", "price", "quota", "enterprise plan",
              "per seat", "lead", "renewal", "crm"],
}
DEPARTMENTS = list(DEPARTMENT_KEYWORDS)


def detect_department_keywords(question: str) -> Optional[str]:
    """Count keyword hits per department; return the winner only if it is unambiguous."""
    q = question.lower()
    scores = {}
    for dept, kws in DEPARTMENT_KEYWORDS.items():
        scores[dept] = sum(1 for kw in kws if re.search(r"\b" + re.escape(kw), q))
    best = max(scores.values())
    if best == 0:
        return None
    winners = [d for d, s in scores.items() if s == best]
    return winners[0] if len(winners) == 1 else None  # tie -> do not guess, do not filter


def detect_department_llm(question: str) -> Optional[str]:
    """Optional LLM detector (needs `pip install anthropic` and ANTHROPIC_API_KEY)."""
    try:
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=10,
            messages=[{"role": "user", "content":
                       f"Which department owns this question? Answer with exactly one of "
                       f"{', '.join(DEPARTMENTS)} or NONE.\nQuestion: {question}"}])
        ans = msg.content[0].text.strip()
        return ans if ans in DEPARTMENTS else None
    except Exception:
        return None


def detect_department(question: str, use_llm: bool = False) -> Optional[str]:
    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        dept = detect_department_llm(question)
        if dept:
            return dept
    return detect_department_keywords(question)


def detect_year_range(question: str, default_year_min: Optional[int] = None):
    """Explicit year in the question wins; otherwise fall back to the default 'current docs only'."""
    m = re.search(r"\b(20\d{2})\b", question)
    if m:
        y = int(m.group(1))
        return y, y
    return default_year_min, None


def auto_filter(question: str, default_year_min: Optional[int] = None,
                use_llm: bool = False) -> MetadataFilter:
    dept = detect_department(question, use_llm=use_llm)
    ymin, ymax = detect_year_range(question, default_year_min)
    return MetadataFilter(department={dept} if dept else None, year_min=ymin, year_max=ymax)
