# Week 7 - Day 3 (First Half): Cross-Encoder Reranking + Metadata Filtering

## Setup
```
pip install -r requirements.txt
```

## Run
```
python task1_rerank.py          # Task 1: top-50 hybrid -> top-5 cross-encoder (needs HuggingFace access)
python task2_filtering.py       # Task 2: filters, auto-detect, outdated doc, access control, filter log
pytest -v                       # Task 2 test cases (run offline)
```
Offline dry run (no model download, numbers NOT valid for submission):
`python task1_rerank.py --demo-offline` and `python task2_filtering.py --tfidf`

## Structure
| Path | What |
|---|---|
| `data/corpus.py` | ~70 chunks with doc_type, department, year, confidentiality + 12 evaluation questions |
| `src/retriever.py` | Hybrid search (BM25 + dense, RRF). Filters applied BEFORE scoring; access control mandatory |
| `src/reranker.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker |
| `src/filters.py` | `MetadataFilter`, `User`, `can_access`, keyword/LLM department detection |
| `src/pipeline.py` | `AutoFilterRetriever` + `FilterLogger` (bonus: logs filters per query to `logs/filters.jsonl`) |
| `task1_rerank.py` | Before/after ranks, latency 50 vs 20, candidate-count choice |
| `task2_filtering.py` | Task 2 demo |
| `tests/test_filters.py` | Task 2 test cases |

## Bi-encoder vs cross-encoder (5 lines)
1. A bi-encoder embeds query and document separately, so document vectors are precomputed and search is fast.
2. A cross-encoder reads query and document together in one pass, so every token can attend to every other token.
3. That joint attention makes it much more accurate at judging relevance.
4. But nothing can be precomputed: each (query, doc) pair is scored at query time, too slow for the whole corpus.
5. So: cheap hybrid search recalls the top-50, the cross-encoder reranks only those down to the top-5.

## Design notes
- **Access control** is enforced inside `HybridRetriever.search` (a `User` is required). A metadata filter can only narrow results, never widen access. Unknown confidentiality labels fail closed (treated as restricted).
- **Pre-filtering**: eligible documents are selected before scoring, so top-k is never thinned out by a post-filter.
- **Auto-filter**: department from keywords (optional LLM via `use_llm=True`); ties/unknown -> no department filter. Default `year_min=2025` removes outdated policies unless the question names a year.
- **Candidate count**: `task1_rerank.py` prints recall, rank quality and latency for 20 vs 50 and picks 20 unless 50 is clearly better.
