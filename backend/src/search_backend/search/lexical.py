"""Lexical (BM25) search: builds the Elasticsearch query and shapes the response.

BM25 scores a product for each query word by
  - how rare the word is across the catalog (IDF): "kors" counts more than "women"
  - how often it appears in the field (TF), with diminishing returns
  - how short the field is: a match in a 10-word title beats one in a 500-word description
"""

from elasticsearch import Elasticsearch

from ..indexing.mapping import INDEX_NAME

# Field boosts: a match in the title is worth 3x a match in the description.
SEARCH_FIELDS = ["title^3", "brand^2", "color", "bullets", "description"]
FACETS = {"brand": "brand.keyword", "color": "color.keyword"}
SOURCE = ["product_id", "title", "brand", "color", "image_url"]


def build_query(q: str, filters: dict[str, list[str]]) -> dict:
    """The `bool` query has two parts with different jobs:
      must   -> decides WHAT matches and HOW it is scored (BM25)
      filter -> only narrows the results; no effect on score, and cacheable
    """
    must = (
        {
            "multi_match": {
                "query": q,
                "fields": SEARCH_FIELDS,
                # best_fields: a product's score comes from its best-matching field
                # (plus 30% of the others via tie_breaker), so "backpack" in both
                # title and bullets isn't simply counted twice.
                "type": "best_fields",
                "tie_breaker": 0.3,
                # Long queries: don't demand every word. Up to 2 words must all
                # match; beyond that 75% of them must.
                "minimum_should_match": "2<75%",
                # Typo tolerance, measured on 5k labeled queries:
                #   none      ndcg .2575  zero-result 8.8%
                #   AUTO      ndcg .2524  zero-result 2.8%  (short words match too loosely)
                #   AUTO:4,8  ndcg .2578  zero-result 5.3%  <- kept
                # AUTO:4,8 = words <4 chars exact, 4-7 chars 1 edit, 8+ chars 2 edits.
                # prefix_length 1: the first letter must be right (cheaper, fewer odd matches).
                "fuzziness": "AUTO:4,8",
                "prefix_length": 1,
            }
        }
        if q.strip()
        else {"match_all": {}}  # empty search box = browse the whole catalog
    )
    return {"bool": {"must": must, "filter": build_filters(filters)}}


def build_filters(filters: dict[str, list[str]]) -> list[dict]:
    """Facet filters, shared by every search mode (lexical, kNN, hybrid)."""
    return [
        {"terms": {FACETS[name]: [v.lower() for v in values]}}
        for name, values in filters.items()
        if values
    ]


def build_aggs(size: int = 20) -> dict:
    """Facet counts: the top values of brand/color among the MATCHING products."""
    return {name: {"terms": {"field": field, "size": size}} for name, field in FACETS.items()}


def search(es: Elasticsearch, q: str, filters: dict[str, list[str]] | None = None,
           page: int = 1, size: int = 24, with_facets: bool = True) -> dict:
    filters = filters or {}
    body = {
        "query": build_query(q, filters),
        "from": (page - 1) * size,   # pagination: skip earlier pages
        "size": size,
        "_source": SOURCE,           # don't ship the long descriptions to the grid
        "track_total_hits": True,    # exact total, not "10,000+"
    }
    if with_facets:
        body["aggs"] = build_aggs()
    res = es.search(index=INDEX_NAME, **body)
    return {
        "query": q,
        "page": page,
        "size": size,
        "total": res["hits"]["total"]["value"],
        "took_ms": res["took"],
        "results": [{**h["_source"], "score": h["_score"]} for h in res["hits"]["hits"]],
        "facets": {
            name: [{"value": b["key"], "count": b["doc_count"]} for b in agg["buckets"]]
            for name, agg in res.get("aggregations", {}).items()
        },
        "es_query": body["query"],   # shown in the UI so you can see what was sent
    }


def get_product(es: Elasticsearch, product_id: str) -> dict | None:
    res = es.options(ignore_status=404).get(index=INDEX_NAME, id=product_id)
    return res["_source"] if res.get("found") else None
