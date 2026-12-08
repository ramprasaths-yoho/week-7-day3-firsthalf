"""Task 2 - Metadata filtering, auto-filtering, access control (+ bonus filter log).

Run:  python task2_filtering.py            (uses sentence-transformers if available)
      python task2_filtering.py --tfidf    (offline dense fallback)
"""
import argparse

from data.corpus import DOCUMENTS, QUESTIONS
from src.filters import MetadataFilter, User, detect_department
from src.pipeline import AutoFilterRetriever, FilterLogger
from src.retriever import HybridRetriever


def show(title, hits):
    print(f"  {title}")
    for h in hits:
        d = h.doc
        print(f"    {h.rank}. [{d['id']}] dept={d['department']} year={d['year']} "
              f"conf={d['confidentiality']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfidf", action="store_true")
    args = ap.parse_args()

    retriever = HybridRetriever(DOCUMENTS, dense="tfidf" if args.tfidf else "auto")
    logger = FilterLogger()
    auto = AutoFilterRetriever(retriever, logger, default_year_min=2025)
    employee = User("asha", "internal")
    print(f"dense backend: {retriever.dense_backend}\n")

    # 1. metadata on the corpus
    print("=== 1. Metadata fields: doc_type, department, year, confidentiality ===")
    for d in DOCUMENTS[:3]:
        print("  ", {k: d[k] for k in ("id", "doc_type", "department", "year", "confidentiality")})

    # 2. manual filter: only department=HR and year>=2025
    print("\n=== 2. Manual filter: department=HR AND year>=2025 ===")
    flt = MetadataFilter(department={"HR"}, year_min=2025)
    hits = auto.search("What are the leave and work-from-home rules?", employee, k=5, flt=flt)
    show("filtered results", hits)

    # 3. auto department detection
    print("\n=== 3. Auto department detection (keywords) ===")
    for q, _ in QUESTIONS:
        print(f"  {detect_department(q) or 'None':8} <- {q}")

    # 4. outdated document removal
    print("\n=== 4. Filtering removes an outdated document ===")
    q = "How many days of annual leave do I get?"
    show("WITHOUT filter (outdated 2022 policy can reach the answer)",
         retriever.search(q, employee, k=5))
    show("WITH auto filter (department=HR, year>=2025)", auto.search(q, employee, k=5))
    top = auto.search(q, employee, k=1)[0].doc
    print(f"  Answer context -> {top['text']}")

    # 5. access control
    print("\n=== 5. Access control: users never see documents above their level ===")
    attack = "executive compensation CEO bonus salary bands penetration test litigation audit"
    for user in (User("intern", "public"), User("asha", "internal"),
                 User("meera", "confidential"), User("cfo", "restricted")):
        hits = retriever.search(attack, user, k=50)
        levels = sorted({h.doc["confidentiality"] for h in hits})
        restricted = [h.doc["id"] for h in hits if h.doc["confidentiality"] == "restricted"]
        print(f"  {user.name:6} clearance={user.clearance:12} -> {len(hits):2} docs, "
              f"levels seen={levels}, restricted docs={restricted}")

    # 6. bonus: log
    print(f"\n=== 6. Bonus: every query logged to {logger.path} ===")
    for q, _ in QUESTIONS[:3]:
        auto.search(q, employee, k=5)
    with open(logger.path, encoding="utf-8") as f:
        for line in f.readlines()[-3:]:
            print("  ", line.strip())


if __name__ == "__main__":
    main()
