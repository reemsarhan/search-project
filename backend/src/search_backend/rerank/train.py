"""Train the re-ranker on the TRAIN queries (see eval/split.py).

  uv run python -m search_backend.rerank.train --retriever lexical
  uv run python -m search_backend.rerank.train --retriever hybrid

For each train query: take the stage-1 top WINDOW, compute the features of every
candidate, and learn to predict its label's gain (E=1, S=0.1, C=0.01, I=0, the
same gains NDCG uses). Sorting by the predicted gain is the new ranking.

Model: gradient-boosted trees (scikit-learn's HistGradientBoostingRegressor), a
few hundred small trees, each one correcting the errors of the ones before. Trees
suit these features: no scaling needed, they find thresholds ("CTR above 8% and
in the top 20") on their own, and they handle missing values (NaN) natively.

Two choices worth knowing about:

* Only JUDGED candidates are training rows (--train-on judged, the default).
  In this dataset every labeled pair has interaction history, but only ~58% of
  unlabeled candidates do. Trained on unlabeled candidates as "gain 0", a model
  learns "has history -> was labeled -> push it up", which games the metrics
  (they count unlabeled as 0) without ranking better. Trained on judged rows only,
  it can only learn "which of the products people saw were the right ones".
* Query history is hidden for MASK_SHARE of the train queries, so the model also
  learns to rank when a query has never been seen (most typed queries in practice):
  it then falls back on product-level popularity.
"""

import argparse
import time

import joblib
import numpy as np
from elasticsearch import Elasticsearch
from sklearn.ensemble import HistGradientBoostingRegressor

from ..eval import metrics as m
from ..eval.runner import load_judgments
from ..eval.split import in_split
from ..search import engine
from .features import FEATURES, history
from .model import MODELS_DIR, WINDOW, model_path

MASK_SHARE = 0.3
# Queries per _msearch call. Hybrid sends 2 searches per query and kNN with k=100 is
# the heaviest search we run: smaller calls keep each one well under the timeout.
BATCH = {"lexical": 200, "hybrid": 50}


def build_dataset(es, retriever: str, train_on: str, limit: int | None, seed: int = 0):
    h = history()
    rng = np.random.default_rng(seed)
    judgments = {q: j for q, j in load_judgments().items() if in_split(q, "train")}
    items = list(judgments.items())
    if limit:
        items = [items[i] for i in rng.choice(len(items), size=min(limit, len(items)), replace=False)]
    X, y = [], []
    step = BATCH[retriever]
    for i in range(0, len(items), step):
        batch = items[i:i + step]
        stage1 = engine.retrieve_batch(es, [j["query"] for _, j in batch], retriever, WINDOW)
        for (qid, j), cands in zip(batch, stage1):
            if not cands:
                continue
            ids = [p for p, _ in cands]
            masked = rng.random() < MASK_SHARE
            feats = h.features(None if masked else qid, ids, [s for _, s in cands])
            labels = [j["labels"].get(p) for p in ids]
            keep = [k for k, lab in enumerate(labels) if lab is not None or train_on == "all"]
            X.append(feats[keep])
            y.append([m.GAIN.get(labels[k], 0.0) for k in keep])
        print(f"\r{min(i + step, len(items))}/{len(items)} train queries", end="", flush=True)
    print()
    return np.vstack(X), np.concatenate(y)


def train(es, retriever: str, train_on: str = "judged", limit: int | None = None) -> dict:
    t0 = time.time()
    X, y = build_dataset(es, retriever, train_on, limit)
    print(f"{len(y):,} training rows, {len(FEATURES)} features")
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0,
    ).fit(X, y)
    MODELS_DIR.mkdir(exist_ok=True)
    info = {"model": model, "features": FEATURES, "retriever": retriever, "train_on": train_on,
            "rows": len(y), "trees": model.n_iter_, "seconds": round(time.time() - t0, 1)}
    joblib.dump(info, model_path(retriever))
    print(f"saved {model_path(retriever)}  ({model.n_iter_} trees, {info['seconds']}s)")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="lexical", choices=["lexical", "hybrid"])
    ap.add_argument("--train-on", default="judged", choices=["judged", "all"])
    ap.add_argument("--limit", type=int, default=None, help="sample N train queries")
    a = ap.parse_args()
    es = Elasticsearch("http://localhost:9200", request_timeout=600, retry_on_timeout=True, max_retries=2)
    train(es, a.retriever, a.train_on, a.limit)
