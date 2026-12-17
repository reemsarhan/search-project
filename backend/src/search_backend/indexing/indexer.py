"""Index the products catalog into Elasticsearch.

Flow:
  1. embed every product (Phase 3), or load the vectors cached by an earlier run
  2. delete + recreate the index with our settings/mapping (a clean rebuild)
  3. stream rows from products.parquet, turn each into a document
  4. send documents in bulk batches (one HTTP call per ~1000 docs, not per doc)
  5. refresh, so everything indexed becomes searchable
Progress is kept in `progress` so the API / indexing page can show it.
"""

import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
from elasticsearch import Elasticsearch, helpers

from ..search import semantic
from .mapping import INDEX_NAME, MAPPINGS, SETTINGS

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
CHUNK_SIZE = 1000


@dataclass
class Progress:
    state: str = "idle"          # idle | running | done | failed
    phase: str | None = None     # embedding | indexing
    embedded: int = 0
    total: int = 0
    indexed: int = 0
    failed: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        end = self.finished_at or time.time()
        d["elapsed_s"] = round(end - self.started_at, 1) if self.started_at else 0
        return d


progress = Progress()


def _clean(value) -> str | None:
    """Empty strings are dropped: a missing field is honest, an "" is noise."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    value = str(value).strip()
    return value or None


def _actions(df: pd.DataFrame, vectors: np.ndarray | None = None):
    """One bulk action per product. `_id` = product_id, so re-indexing overwrites
    instead of creating duplicates."""
    for i, row in enumerate(df.itertuples(index=False)):
        doc = {
            "product_id": row.product_id,
            "title": _clean(row.product_title),
            "description": _clean(row.product_description),
            "bullets": _clean(row.product_bullet_point),
            "brand": _clean(row.product_brand),
            "color": _clean(row.product_color),
            "image_url": _clean(row.image_url),
        }
        if vectors is not None:
            # 5 decimals: same ranking, ~40% less JSON to send
            doc[semantic.EMBED_FIELD] = np.round(vectors[i], 5).tolist()
        yield {"_index": INDEX_NAME, "_id": row.product_id,
               "_source": {k: v for k, v in doc.items() if v is not None}}


def recreate_index(es: Elasticsearch) -> None:
    es.indices.delete(index=INDEX_NAME, ignore_unavailable=True)
    es.indices.create(index=INDEX_NAME, settings=SETTINGS, mappings=MAPPINGS)


def run_indexing(es: Elasticsearch, with_vectors: bool = True) -> None:
    with progress._lock:
        if progress.state == "running":
            raise RuntimeError("indexing already running")
        progress.__init__()
        progress.state, progress.started_at = "running", time.time()
    try:
        df = pd.read_parquet(DATA_DIR / "products.parquet")
        progress.total = len(df)
        vectors = None
        if with_vectors:
            progress.phase = "embedding"
            vectors = semantic.load_or_compute_product_vectors(
                df, DATA_DIR, progress=lambda n: setattr(progress, "embedded", n))
            progress.embedded = len(df)
        progress.phase = "indexing"
        recreate_index(es)
        # While bulk loading, don't refresh every second (default): it wastes work.
        es.indices.put_settings(index=INDEX_NAME, settings={"refresh_interval": "-1"})
        for ok, _ in helpers.streaming_bulk(
            es, _actions(df, vectors), chunk_size=CHUNK_SIZE, raise_on_error=False, max_retries=3
        ):
            if ok:
                progress.indexed += 1
            else:
                progress.failed += 1
        es.indices.put_settings(index=INDEX_NAME, settings={"refresh_interval": "1s"})
        es.indices.refresh(index=INDEX_NAME)
        progress.state = "done"
    except Exception as e:  # surfaced on the status endpoint
        progress.state, progress.error = "failed", repr(e)
        raise
    finally:
        progress.finished_at = time.time()


if __name__ == "__main__":
    import sys
    client = Elasticsearch("http://localhost:9200", request_timeout=60)
    t = threading.Thread(target=run_indexing, args=(client,), daemon=True)
    t.start()
    while t.is_alive():
        s = progress.snapshot()
        print(f"\r{s['state']} {s['phase']} embedded={s['embedded']} {s['indexed']}/{s['total']} failed={s['failed']} {s['elapsed_s']}s", end="", flush=True)
        time.sleep(1)
    print("\n", progress.snapshot())
    sys.exit(0 if progress.state == "done" else 1)
