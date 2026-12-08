"""Task 1 - Cross-encoder reranking (top-50 -> top-5).

Run:   python task1_rerank.py
Offline stand-in (no HuggingFace access, numbers NOT valid for submission):
       python task1_rerank.py --demo-offline
"""
import argparse
import json
import os
import statistics
import time

from data.corpus import DOCUMENTS, QUESTIONS, QUESTIONS_HARD
from src.filters import User
from src.retriever import HybridRetriever

BI_VS_CROSS = """\
1. A bi-encoder embeds the query and each document separately, so document vectors are precomputed once and searched fast.
2. A cross-encoder reads the query and document together in one transformer pass, so every token can attend to every other token.
3. That joint attention makes the cross-encoder much more accurate at judging relevance than comparing two separate vectors.
4. But it cannot precompute anything: it must score every (query, doc) pair at query time, so it is far too slow for the whole corpus.
5. So we use both: the bi-encoder/hybrid search recalls top-50 cheaply, then the cross-encoder reranks only those to the best 5."""

MISS_RANK = 51  # penalty rank when the correct chunk is not in the candidate list


def rank_of(hits, doc_id, miss=MISS_RANK):
    for i, h in enumerate(hits, start=1):
        if h.doc["id"] == doc_id:
            return i
    return miss


def time_rerank(reranker, retrieved, n, repeats=3):
    """Mean/p95 latency (ms) of reranking the first n candidates, over all questions."""
    times = []
    reranker.rerank(QUESTIONS[0][0], retrieved[0][:n], top_k=5)  # warm-up
    for _ in range(repeats):
        for (q, _), hits in zip(QUESTIONS, retrieved):
            t0 = time.perf_counter()
            reranker.rerank(q, hits[:n], top_k=5)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return statistics.mean(times), times[int(0.95 * (len(times) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-offline", action="store_true")
    ap.add_argument("--questions", choices=["hard", "easy"], default="hard")
    args = ap.parse_args()
    global QUESTIONS
    QUESTIONS = QUESTIONS_HARD if args.questions == "hard" else QUESTIONS

    if args.demo_offline:
        from src.reranker import OverlapReranker
        reranker = OverlapReranker()
        retriever = HybridRetriever(DOCUMENTS, dense="tfidf")
        print("!! OFFLINE DEMO: stand-in reranker + TF-IDF dense. Not the real cross-encoder.\n")
    else:
        from src.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker()
        retriever = HybridRetriever(DOCUMENTS, dense="auto")
    print(f"dense backend: {retriever.dense_backend} | reranker: {reranker.name}")

    admin = User("admin", "restricted")  # sees everything, so Task 1 measures pure ranking quality
    retrieved = [retriever.search(q, admin, k=50) for q, _ in QUESTIONS]

    # ---- 1 & 2: before/after rank for the 12 questions --------------------
    print(f"\n{'#':>2} {'before':>7} {'after':>6}  question")
    before, after = [], []
    for i, ((q, gold), hits) in enumerate(zip(QUESTIONS, retrieved), start=1):
        b = rank_of(hits, gold)
        full = reranker.rerank(q, hits, top_k=len(hits))   # full order, to get the exact new rank
        a = rank_of(full, gold)
        before.append(b)
        after.append(a)
        mark = "" if a <= 5 else "  (not in top-5)"
        print(f"{i:>2} {b:>7} {a:>6}  {q[:60]}{mark}")
    avg_b, avg_a = statistics.mean(before), statistics.mean(after)

    # ---- 3: latency 50 vs 20 candidates ----------------------------------
    lat50, p95_50 = time_rerank(reranker, retrieved, 50)
    lat20, p95_20 = time_rerank(reranker, retrieved, 20)
    after20 = []
    for (q, gold), hits in zip(QUESTIONS, retrieved):
        full = reranker.rerank(q, hits[:20], top_k=20)
        after20.append(rank_of(full, gold))
    avg_a20 = statistics.mean(after20)
    recall20 = sum(b <= 20 for b in before) / len(before)
    recall50 = sum(b <= 50 for b in before) / len(before)

    print("\n--- candidate depth: quality vs latency ---")
    print(f"{'candidates':>10} {'recall':>7} {'avg rank after':>15} {'mean ms':>9} {'p95 ms':>8}")
    print(f"{20:>10} {recall20:>7.0%} {avg_a20:>15.2f} {lat20:>9.1f} {p95_20:>8.1f}")
    print(f"{50:>10} {recall50:>7.0%} {avg_a:>15.2f} {lat50:>9.1f} {p95_50:>8.1f}")

    # ---- 5: choose candidate count (rule: take 20 unless 50 is clearly better) ----
    chosen = 20 if (avg_a20 - avg_a) <= 0.2 and recall20 >= recall50 else 50
    print(f"\nChosen candidate count: {chosen} "
          f"(quality gap 20 vs 50 = {avg_a20 - avg_a:+.2f} ranks, "
          f"latency {lat20:.0f} ms vs {lat50:.0f} ms)")

    print(f"\nCorrect chunk average rank: {avg_b:.1f} -> {avg_a:.1f} | "
          f"Rerank latency for 50 candidates: {lat50:.0f} ms")

    print("\n--- Bi-encoder vs cross-encoder ---\n" + BI_VS_CROSS)

    os.makedirs("results", exist_ok=True)
    out = "results/task1_offline_demo.json" if args.demo_offline else "results/task1_results.json"
    with open(out, "w") as f:
        json.dump(dict(reranker=reranker.name, dense=retriever.dense_backend,
                       avg_rank_before=avg_b, avg_rank_after=avg_a,
                       latency_ms_50=lat50, latency_ms_20=lat20,
                       avg_rank_after_20=avg_a20, chosen_candidates=chosen,
                       before=before, after=after), f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

