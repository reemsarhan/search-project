"""Settings and mapping of the `products` index.

A mapping is the index's schema: for each field it decides
  - is it searchable as words (`text`), or only as an exact value (`keyword`)?
  - which analyzer turns the text into the tokens stored in the inverted index?
"""

from ..search.semantic import DIMS

INDEX_NAME = "products"

SETTINGS = {
    # One shard is plenty for 181k docs; zero replicas because we run one node
    # (a replica can never be placed on the same node, so the index would stay yellow).
    "number_of_shards": 1,
    "number_of_replicas": 0,
    "analysis": {
        "normalizer": {
            # For keyword fields: "Black", "black " and "BLACK" become one facet value.
            "lowercase_trim": {"type": "custom", "filter": ["lowercase", "trim"]},
        },
    },
}

# Facet subfield. `eager_global_ordinals` builds the value->ordinal table used by
# `terms` aggregations at refresh time; without it the FIRST search after indexing
# pays for it (we measured ~8-20s on 57k brands), every later search is fast.
KEYWORD_FACET = {"type": "keyword", "normalizer": "lowercase_trim", "eager_global_ordinals": True}

MAPPINGS = {
    # Reject fields we did not declare, so a typo in the indexer fails loudly.
    "dynamic": "strict",
    "properties": {
        # The Amazon ASIN. Only ever looked up exactly, never searched as words.
        "product_id": {"type": "keyword"},

        # The `english` analyzer: lowercase -> drop stop words ("the", "for")
        # -> stem ("backpacks" -> "backpack", "running" -> "run").
        # So the query "women backpacks" matches a title "Women's Backpack".
        "title": {"type": "text", "analyzer": "english"},
        "description": {"type": "text", "analyzer": "english"},
        "bullets": {"type": "text", "analyzer": "english"},

        # Brand is searched AND filtered/faceted, so it is indexed twice:
        #   brand          -> text, so "kors" matches "Michael Kors"
        #   brand.keyword  -> exact value for filters and facet counts
        "brand": {
            "type": "text",
            "analyzer": "english",
            "fields": {"keyword": KEYWORD_FACET},
        },
        "color": {
            "type": "text",
            "analyzer": "english",
            "fields": {"keyword": KEYWORD_FACET},
        },

        # Only displayed, never searched: `index: false` keeps it out of the inverted index.
        "image_url": {"type": "keyword", "index": False},

        # Phase 3: the product's embedding (see search/semantic.py). Not an inverted
        # index: Elasticsearch builds an HNSW graph, a layered "small world" graph
        # where each vector links to its near neighbours, so a kNN search walks a
        # few hundred nodes instead of comparing against all 181k vectors.
        #   cosine     the vectors are unit length, so it's the angle between them
        #   int8_hnsw  each float stored as one byte: 4x less memory, ~same ranking
        "embedding": {
            "type": "dense_vector",
            "dims": DIMS,
            "index": True,
            "similarity": "cosine",
            "index_options": {"type": "int8_hnsw"},
        },
    },
}
