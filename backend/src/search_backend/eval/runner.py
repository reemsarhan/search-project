"""Run every labeled query through the search engine and score the results.

  uv run python -m search_backend.eval.runner --variant lexical [--limit 2000]

Writes backend/runs/<timestamp>_<variant>.json: overall averages + one row per
query (its metrics and its top-10 with labels), which the dashboard reads.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from elasticsearch import Elasticsearch

from ..indexing.indexer import DATA_DIR
from ..indexing.mapping import INDEX_NAME
from ..search import lexical
from . import metrics as m

RUNS_DIR = Path(__file__).resolve().parents[3] / "runs"
K = 10
BATCH = 200


def load_judgments(limit: int | None = None, seed: int = 42) -> dict[int, dict]:
    """{query_id: {"query": text, "labels": {product_id: label}}}"""
    df = pd.read_parquet(DATA_DIR / "query_product_pairs.parquet",
                         columns=["query_id", "query", "product_id", "esci_label"])
    ids = df.query_id.drop_duplicates()
    if limit:
        ids = ids.sample(n=min(limit, len(ids)), random_state=seed)
        df = df[df.query_id.isin(ids)]
    return {
        qid: {"query": g["query"].iat[0], "labels": dict(zip(g.product_id, g.esci_label))}
        for qid, g in df.groupby("query_id")
    }


def search_top_k(es: Elasticsearch, queries: list[str]) -> list[list[str]]:
    """One _msearch call per batch: 200 searches in one HTTP round trip."""
    body = []
    for q in queries:
        body += [{"index": INDEX_NAME},
                 {"query": lexical.build_query(q, {}), "size": K, "_source": False}]
    res = es.msearch(searches=body)
    return [[h["_id"] for h in r["hits"]["hits"]] if "hits" in r else [] for r in res["responses"]]


def evaluate(es: Elasticsearch, variant: str, limit: int | None = None) -> dict:
    judgments = load_judgments(limit)
    items = list(judgments.items())
    rows, t0 = [], time.time()
    for i in range(0, len(items), BATCH):
        batch = items[i:i + BATCH]
        for (qid, j), ranked in zip(batch, search_top_k(es, [j["query"] for _, j in batch])):
            labels = j["labels"]
            rows.append({
                "query_id": int(qid),
                "query": j["query"],
                "has_exact": m.has_relevant(labels),
                "ndcg": m.ndcg_at_k(ranked, labels, K),
                "rr": m.reciprocal_rank(ranked, labels, K),
                "precision": m.precision_at_k(ranked, labels, K),
                "recall": m.recall_at_k(ranked, labels, K),
                "judged": m.judged_at_k(ranked, labels, K),
                "n_results": len(ranked),
                "top": [{"product_id": p, "label": labels.get(p)} for p in ranked],
            })
        print(f"\r{len(rows)}/{len(items)} queries", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    with_exact = df[df.has_exact]
    summary = {
        "variant": variant,
        "k": K,
        "queries": len(df),
        "queries_with_exact": len(with_exact),
        f"ndcg@{K}": df.ndcg.mean(),
        f"mrr@{K}": with_exact.rr.mean(),          # only queries that HAVE an exact item
        f"precision@{K}": df.precision.mean(),
        f"recall@{K}": with_exact.recall.mean(),
        f"judged@{K}": df.judged.mean(),
        "zero_results": float((df.n_results == 0).mean()),
        "seconds": round(time.time() - t0, 1),
    }
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{variant}.json"
    out.write_text(json.dumps({"summary": summary, "queries": rows}))
    summary["file"] = str(out)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lexical")
    ap.add_argument("--limit", type=int, default=None, help="sample N queries (default: all)")
    args = ap.parse_args()
    s = evaluate(Elasticsearch("http://localhost:9200", request_timeout=120), args.variant, args.limit)
    for key, val in s.items():
        print(f"{key:>20}: {val:.4f}" if isinstance(val, float) else f"{key:>20}: {val}")
