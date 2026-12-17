"""Semantic search: embeddings + k-nearest-neighbour (kNN) search.

BM25 matches WORDS: "sofa" never finds a title that only says "couch". An embedding
model turns a text into a vector (384 numbers) so that texts with similar MEANING
land close together, whatever words they use. Search becomes:
  1. at index time: embed every product, store the vector in a `dense_vector` field
  2. at query time: embed the query, ask Elasticsearch for the k closest vectors

Model: BAAI/bge-small-en-v1.5 (33M parameters, 384 dims). Small enough to embed the
whole catalog in ~2 minutes on a laptop, and strong on retrieval benchmarks. It is
asymmetric: queries get an instruction prefix, products don't.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_FIELD = "embedding"


def _device() -> str:
    import torch
    if torch.backends.mps.is_available():   # Apple GPU
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def model():
    """Loaded once per process (~1s), on first use: the API starts fast and
    pure-lexical use never pays for torch."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device=_device())


def product_text(title, brand, color) -> str:
    """What the model reads for a product. Titles carry the information (half the
    products have no description), brand and color add what titles often omit."""
    parts = [title or ""]
    if brand:
        parts.append(f"Brand: {brand}")
    if color:
        parts.append(f"Color: {color}")
    return ". ".join(parts)


def embed_texts(texts: list[str], batch_size: int = 256, progress=None) -> np.ndarray:
    """Unit-length vectors, so cosine similarity = dot product."""
    out = []
    for i in range(0, len(texts), batch_size * 20):
        chunk = texts[i:i + batch_size * 20]
        out.append(model().encode(chunk, batch_size=batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True))
        if progress:
            progress(i + len(chunk))
    return np.vstack(out).astype(np.float32)


def embed_queries(queries: list[str]) -> np.ndarray:
    return embed_texts([QUERY_PREFIX + q for q in queries], batch_size=512)


@lru_cache(maxsize=2048)
def _embed_query_cached(q: str) -> tuple[float, ...]:
    return tuple(embed_queries([q])[0].tolist())


def embed_query(q: str) -> list[float]:
    """~10 ms per query; repeated queries (paging, facet clicks) come from the cache."""
    return list(_embed_query_cached(q.strip().lower()))


# ------------------------------------------------------------- product vectors cache
def cache_path(data_dir: Path) -> Path:
    return data_dir / "embeddings" / f"{MODEL_NAME.split('/')[-1]}.npz"


def load_or_compute_product_vectors(df, data_dir: Path, progress=None) -> np.ndarray:
    """Embedding the catalog is the slow step (~2 min on an M-series GPU, much longer
    on CPU), so the vectors are saved next to the data and reused while the catalog
    is unchanged. Delete the file to force a recompute (e.g. after changing
    `product_text`)."""
    path = cache_path(data_dir)
    ids = df.product_id.to_numpy().astype(str)
    if path.is_file():
        cached = np.load(path)
        if np.array_equal(cached["ids"], ids):
            return cached["vectors"].astype(np.float32)
    texts = [product_text(t, b, c) for t, b, c in
             zip(df.product_title, df.product_brand, df.product_color)]
    texts = [str(t) if t is not None else "" for t in texts]
    vectors = embed_texts(texts, progress=progress)
    path.parent.mkdir(exist_ok=True)
    # float16 halves the file (140 MB); the precision loss is far below what matters
    # for ranking, and Elasticsearch quantizes to int8 anyway (see mapping.py).
    np.savez(path, ids=ids, vectors=vectors.astype(np.float16))
    return vectors


# ------------------------------------------------------------------- the query
def build_knn(vector: list[float], k: int, filter_clauses: list[dict]) -> dict:
    """Approximate kNN over the HNSW graph.
    num_candidates: how many neighbours each shard explores before keeping the best
    k. Higher = closer to exact search, slower. 2-3x k is the usual trade-off.
    The facet filters are applied DURING the graph search, so we still get k
    results that all match the filters (a post-filter could leave fewer)."""
    knn = {"field": EMBED_FIELD, "query_vector": vector, "k": k,
           "num_candidates": max(2 * k, 100)}
    if filter_clauses:
        knn["filter"] = filter_clauses
    return knn


def is_ready(es, index: str) -> bool:
    """True when the index has products with vectors (indexed after Phase 3)."""
    res = es.options(ignore_status=404).count(
        index=index, query={"exists": {"field": EMBED_FIELD}})
    return res.get("count", 0) > 0
