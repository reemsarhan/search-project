"""Run every labeled query through the search engine and score the results.

  uv run python -m search_backend.eval.runner --variant lexical [--limit 2000]
  variants: lexical | semantic | hybrid | lexical+rerank | hybrid+rerank
            | lexical+rerank-noquery | hybrid+rerank-noquery
  (-noquery: the re-ranker may not use this query's own history, as for a new query)
  --split all|train|test: re-rank variants default to (and should use) test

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
from ..rerank import model as reranker
from ..search import engine
from . import metrics as m
from .split import in_split

RUNS_DIR = Path(__file__).resolve().parents[3] / "runs"
K = 10
BATCH = 200          # queries per _msearch call; 50 when a call carries kNN searches


VARIANTS = ["lexical", "semantic", "hybrid", "lexical+rerank", "hybrid+rerank",
            "lexical+rerank-noquery", "hybrid+rerank-noquery"]


def load_judgments(limit: int | None = None, seed: int = 42,
                   split: str = "all") -> dict[int, dict]:
    """{query_id: {"query": text, "labels": {product_id: label}}}"""
    df = pd.read_parquet(DATA_DIR / "query_product_pairs.parquet",
                         columns=["query_id", "query", "product_id", "esci_label"])
    df = df[[in_split(q, split) for q in df.query_id]]
    ids = df.query_id.drop_duplicates()
    if limit:
        ids = ids.sample(n=min(limit, len(ids)), random_state=seed)
        df = df[df.query_id.isin(ids)]
    return {
        qid: {"query": g["query"].iat[0], "labels": dict(zip(g.product_id, g.esci_label))}
        for qid, g in df.groupby("query_id")
    }


def parse_variant(variant: str) -> tuple[str, str | None]:
    """"hybrid+rerank" -> ("hybrid", "rerank")"""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    mode, _, rerank = variant.partition("+")
    return mode, rerank or None


def search_top_k(es: Elasticsearch, variant: str, queries: list[str],
                 query_ids: list[int]) -> list[list[str]]:
    """The same code path as the website (search/engine.py), batched: one _msearch
    call per 200 queries. Re-rank variants fetch the top WINDOW, re-rank, keep K."""
    mode, rerank = parse_variant(variant)
    n = reranker.WINDOW if rerank else K
    stage1 = engine.retrieve_batch(es, queries, mode, n)
    if not rerank:
        return [[p for p, _ in c] for c in stage1]
    return [[p for p, _ in reranker.rerank(mode, c, query_id=qid,
                                           use_query_history=(rerank == "rerank"))][:K]
            for qid, c in zip(query_ids, stage1)]


def evaluate(es: Elasticsearch, variant: str, limit: int | None = None,
             split: str | None = None) -> dict:
    mode, rerank = parse_variant(variant)
    if rerank:
        reranker.load(mode)        # fail now, not after the first batch
    # Learned models must be scored on queries they did not learn from.
    split = split or ("test" if rerank else "all")
    judgments = load_judgments(limit, split=split)
    items = list(judgments.items())
    rows, t0 = [], time.time()
    step = BATCH if mode == "lexical" else 50
    for i in range(0, len(items), step):
        batch = items[i:i + step]
        ranked_lists = search_top_k(es, variant, [j["query"] for _, j in batch],
                                    [int(qid) for qid, _ in batch])
        for (qid, j), ranked in zip(batch, ranked_lists):
            labels = j["labels"]
            rows.append({
                "query_id": int(qid),
                "query": j["query"],
                "has_exact": m.has_relevant(labels),
                "ndcg": m.ndcg_at_k(ranked, labels, K),
                "ndcg_judged": m.ndcg_judged_at_k(ranked, labels, K),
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
        "split": split,
        "k": K,
        "queries": len(df),
        "queries_with_exact": len(with_exact),
        f"ndcg@{K}": df.ndcg.mean(),
        f"ndcg_judged@{K}": df.ndcg_judged.mean(),
        f"mrr@{K}": with_exact.rr.mean(),          # only queries that HAVE an exact item
        f"precision@{K}": df.precision.mean(),
        f"recall@{K}": with_exact.recall.mean(),
        f"judged@{K}": df.judged.mean(),
        "zero_results": float((df.n_results == 0).mean()),
        "seconds": round(time.time() - t0, 1),
    }
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{variant}_{split}.json"
    out.write_text(json.dumps({"summary": summary, "queries": rows}))
    summary["file"] = str(out)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lexical", choices=VARIANTS)
    ap.add_argument("--limit", type=int, default=None, help="sample N queries (default: all)")
    ap.add_argument("--split", default=None, choices=["all", "train", "test"])
    args = ap.parse_args()
    s = evaluate(Elasticsearch("http://localhost:9200", request_timeout=600,
                               retry_on_timeout=True, max_retries=2),
                 args.variant, args.limit, args.split)
    for key, val in s.items():
        print(f"{key:>20}: {val:.4f}" if isinstance(val, float) else f"{key:>20}: {val}")
