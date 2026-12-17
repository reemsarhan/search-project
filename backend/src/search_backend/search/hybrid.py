"""Hybrid search: combine the lexical and the semantic result lists.

The two scores can't simply be added: BM25 is unbounded (5? 40?) and depends on
the query, cosine similarity sits in a narrow 0.6-0.9 band. Reciprocal Rank Fusion
ignores scores and uses only positions:

    rrf(product) = sum over lists of 1 / (k + rank in that list)

A product ranked 1st by BM25 and 3rd by kNN beats one that is 1st in only one
list. k (60, from the original paper) damps the top: rank 1 vs 2 matters little,
appearing in both lists matters a lot.

Elasticsearch has RRF built in (the `rrf` retriever), but it needs a paid license
on 8.x, so we fuse here: two searches in one _msearch call, then 10 lines of Python.
"""

RRF_K = 60


def rrf(*ranked_lists: list[str], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
