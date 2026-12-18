"""One entry point for every search mode, used by the API and by the evaluation,
so the dashboard always measures exactly what the website serves.

    mode     lexical   BM25 (Phase 1)
             semantic  kNN on embeddings (Phase 3)
             hybrid    both, fused with RRF (Phase 3)
    rerank   re-order the top WINDOW with the interaction history (Phase 2)

Lexical without re-ranking is served straight by lexical.search (deep paging,
exact totals). Every other mode works on a window of the top WINDOW candidates:
kNN returns k neighbours, not "all matching documents", and a re-ranker only
scores a short list.
"""

import time

from elasticsearch import Elasticsearch

from ..indexing.mapping import INDEX_NAME
from ..rerank import model as reranker
from . import hybrid, lexical, semantic

MODES = ("lexical", "semantic", "hybrid")
WINDOW = reranker.WINDOW


def _lexical_body(q: str, filters: dict, n: int) -> dict:
    return {"query": lexical.build_query(q, filters), "size": n, "_source": False}


def _knn_body(vector: list[float], filters: dict, n: int) -> dict:
    return {"knn": semantic.build_knn(vector, n, lexical.build_filters(filters)),
            "size": n, "_source": False}


def _hits(res: dict) -> list[tuple[str, float]]:
    return [(h["_id"], h["_score"]) for h in res.get("hits", {}).get("hits", [])]


def retrieve_batch(es: Elasticsearch, queries: list[str], mode: str, n: int = WINDOW,
                   filters: dict | None = None) -> list[list[tuple[str, float]]]:
    """Stage 1 for many queries at once (evaluation, training): one _msearch call.
    Returns, per query, [(product_id, score)] best first."""
    filters = filters or {}
    vectors = semantic.embed_queries(queries).tolist() if mode != "lexical" else None
    body = []
    for i, q in enumerate(queries):
        if mode in ("lexical", "hybrid"):
            body += [{"index": INDEX_NAME}, _lexical_body(q, filters, n)]
        if mode in ("semantic", "hybrid"):
            body += [{"index": INDEX_NAME}, _knn_body(vectors[i], filters, n)]
    responses = es.msearch(searches=body)["responses"] if body else []
    if mode != "hybrid":
        return [_hits(r) for r in responses]
    out = []
    for lex, knn in zip(responses[::2], responses[1::2]):
        out.append(hybrid.rrf([p for p, _ in _hits(lex)], [p for p, _ in _hits(knn)])[:n])
    return out


def search(es: Elasticsearch, q: str, filters: dict[str, list[str]] | None = None,
           page: int = 1, size: int = 24, mode: str = "lexical", rerank: bool = False) -> dict:
    """Same response shape as lexical.search, so the frontend needs no special case."""
    filters = filters or {}
    t0 = time.perf_counter()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if not q.strip() or (mode == "lexical" and not rerank):
        # Empty query = browsing: nothing to embed, nothing to re-rank.
        return {**lexical.search(es, q, filters, page, size), "mode": "lexical", "rerank": False}

    # Stage 1: one _msearch with the lexical and/or kNN search (+ facet counts).
    searches, shown = [], {}
    if mode in ("lexical", "hybrid"):
        body = {**_lexical_body(q, filters, WINDOW), "aggs": lexical.build_aggs(),
                "track_total_hits": True}
        searches += [{"index": INDEX_NAME}, body]
        shown["lexical"] = body["query"]
    if mode in ("semantic", "hybrid"):
        body = _knn_body(semantic.embed_query(q), filters, WINDOW)
        if mode == "semantic":
            body["aggs"] = lexical.build_aggs()  # facets of the k neighbours
        searches += [{"index": INDEX_NAME}, body]
        knn = dict(body["knn"])
        knn["query_vector"] = knn["query_vector"][:4] + [f"... {semantic.DIMS} numbers"]
        shown["knn"] = knn
    res = es.msearch(searches=searches)["responses"]
    for r in res:
        if "error" in r:
            raise RuntimeError(r["error"].get("reason", r["error"]))

    if mode == "hybrid":
        ranked = hybrid.rrf([p for p, _ in _hits(res[0])], [p for p, _ in _hits(res[1])])[:WINDOW]
        shown["fusion"] = {"rrf": {"k": hybrid.RRF_K, "window": WINDOW}}
    else:
        ranked = _hits(res[0])
    matched = res[0]["hits"]["total"]["value"]   # lexical: all matches; semantic: k

    # Stage 2: re-rank the window with the interaction history.
    # Only for queries seen before: without the query's own history the model falls
    # back on product popularity, which measured WORSE than no re-ranking at all
    # (variant *+rerank-noquery on the dashboard). So an unseen query keeps the
    # stage-1 order.
    if rerank:
        retriever = "hybrid" if mode == "hybrid" else "lexical"
        qid = reranker.history().query_id(q)
        if qid is not None:
            ranked = reranker.rerank(retriever, ranked, query_id=qid)
        shown["rerank"] = {"model": reranker.model_path(retriever).name, "window": WINDOW,
                           "applied": qid is not None,
                           "reason": "query has interaction history" if qid is not None
                           else "skipped: no interaction history for this query"}

    # Fetch the displayed page only.
    start = (page - 1) * size
    page_hits = ranked[start:start + size]
    docs = {}
    if page_hits:
        got = es.mget(index=INDEX_NAME, ids=[p for p, _ in page_hits], source=lexical.SOURCE)
        docs = {d["_id"]: d["_source"] for d in got["docs"] if d.get("found")}
    return {
        "query": q, "page": page, "size": size,
        "total": len(ranked),          # the window: what can be paged through
        "matched": matched,
        # wall time: includes embedding the query and re-ranking, not only Elasticsearch
        "took_ms": round((time.perf_counter() - t0) * 1000),
        "results": [{**docs[p], "score": s} for p, s in page_hits if p in docs],
        "facets": {
            name: [{"value": b["key"], "count": b["doc_count"]} for b in agg["buckets"]]
            for name, agg in res[0].get("aggregations", {}).items()
        },
        "es_query": shown,
        "mode": mode,
        "rerank": rerank,
    }
