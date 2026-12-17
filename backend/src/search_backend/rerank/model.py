"""The re-ranker at serve time: load a trained model, re-order candidates.

Two-stage ranking, the usual shape of production search:
  stage 1  retrieval (BM25 or hybrid) finds the top WINDOW candidates out of 181k:
           fast, cheap per document, only looks at text
  stage 2  the re-ranker scores just those candidates with richer features (here:
           what users did with them) and re-orders them
"""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from .features import history

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
WINDOW = 100   # candidates the re-ranker sees; beyond the first page users rarely go


def model_path(retriever: str) -> Path:
    return MODELS_DIR / f"reranker_{retriever}.joblib"


def is_trained(retriever: str) -> bool:
    return model_path(retriever).is_file()


@lru_cache(maxsize=4)
def load(retriever: str) -> dict:
    if not is_trained(retriever):
        raise FileNotFoundError(
            f"no re-ranker for '{retriever}': run "
            f"`uv run python -m search_backend.rerank.train --retriever {retriever}`")
    return joblib.load(model_path(retriever))


def rerank(retriever: str, candidates: list[tuple[str, float]], *, query: str | None = None,
           query_id: int | None = None, use_query_history: bool = True) -> list[tuple[str, float]]:
    """candidates: [(product_id, stage-1 score)] best first. Returns the same products,
    re-ordered, with the re-ranker's score. Ties keep the stage-1 order."""
    if not candidates:
        return []
    h = history()
    if query_id is None and query is not None:
        query_id = h.query_id(query)
    if not use_query_history:
        query_id = None
    ids = [pid for pid, _ in candidates]
    X = h.features(query_id, ids, [s for _, s in candidates])
    scores = load(retriever)["model"].predict(X)
    order = np.argsort(-scores, kind="stable")
    return [(ids[i], float(scores[i])) for i in order]
