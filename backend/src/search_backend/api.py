"""HTTP API used by the frontend. Run: uv run uvicorn search_backend.api:app --reload"""

import threading

from elasticsearch import Elasticsearch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from .indexing import indexer
from .rerank import model as reranker
from .search import engine, lexical, semantic

es = Elasticsearch("http://localhost:9200", request_timeout=60)
MAX_RESULT_WINDOW = 10_000
app = FastAPI(title="Search Project API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/", include_in_schema=False)
def root():
    """No page here: send people to the interactive API docs (Swagger UI)."""
    return RedirectResponse("/docs")


@app.get("/search")
def search(q: str = "", page: int = Query(1, ge=1), size: int = Query(24, ge=1, le=100),
           brand: list[str] = Query(default=[]), color: list[str] = Query(default=[]),
           mode: str = Query("lexical", pattern="^(lexical|semantic|hybrid)$"),
           rerank: bool = False):
    # Elasticsearch refuses from+size beyond index.max_result_window (10,000 by default):
    # deep pagination is expensive, every shard must collect from+size hits.
    if page * size > MAX_RESULT_WINDOW:
        raise HTTPException(400, f"cannot page past result {MAX_RESULT_WINDOW}")
    if mode != "lexical" and q.strip() and not semantic.is_ready(es, indexer.INDEX_NAME):
        raise HTTPException(409, "the index has no embeddings yet: re-run indexing")
    try:
        return engine.search(es, q, {"brand": brand, "color": color}, page, size, mode, rerank)
    except FileNotFoundError as e:   # re-ranker not trained yet
        raise HTTPException(409, str(e))


@app.get("/search/capabilities")
def capabilities():
    """Which modes can run right now: the frontend greys out the others."""
    return {
        "semantic": semantic.is_ready(es, indexer.INDEX_NAME),
        "rerank": {r: reranker.is_trained(r) for r in ("lexical", "hybrid")},
        "rerank_window": reranker.WINDOW,
    }


@app.get("/products/{product_id}")
def product(product_id: str):
    doc = lexical.get_product(es, product_id)
    if doc is None:
        raise HTTPException(404, "product not found")
    return doc


@app.post("/index", status_code=202)
def start_indexing():
    if indexer.progress.state == "running":
        raise HTTPException(409, "indexing already running")
    threading.Thread(target=indexer.run_indexing, args=(es,), daemon=True).start()
    return indexer.progress.snapshot()


@app.get("/index/status")
def index_status():
    status = indexer.progress.snapshot()
    count = es.options(ignore_status=404).count(index=indexer.INDEX_NAME)
    status["docs_in_index"] = count.get("count", 0)
    return status


# ---------------------------------------------------------------- evaluation
import json  # noqa: E402
from functools import lru_cache  # noqa: E402

from .eval import runner  # noqa: E402

eval_job = {"state": "idle", "error": None, "summary": None}


@lru_cache(maxsize=8)
def _load_run(name: str) -> dict:
    path = runner.RUNS_DIR / f"{name}.json"
    if not path.is_file() or path.parent != runner.RUNS_DIR:
        raise HTTPException(404, "run not found")
    return json.loads(path.read_text())


@app.get("/eval/runs")
def eval_runs():
    """Newest first. Only summaries: the per-query rows are large."""
    runs = []
    for path in sorted(runner.RUNS_DIR.glob("*.json"), reverse=True):
        runs.append({"id": path.stem, **_load_run(path.stem)["summary"]})
    return {"runs": runs, "job": eval_job}


@app.get("/eval/runs/{run_id}")
def eval_run(run_id: str, sort: str = "ndcg", order: str = "asc", q: str = "",
             only_with_exact: bool = False, page: int = Query(1, ge=1),
             size: int = Query(50, ge=1, le=200)):
    """Per-query rows. Default sort = worst NDCG first: that's where to look."""
    run = _load_run(run_id)
    rows = run["queries"]
    if q:
        rows = [r for r in rows if q.lower() in r["query"].lower()]
    if only_with_exact:
        rows = [r for r in rows if r["has_exact"]]
    if sort not in {"ndcg", "ndcg_judged", "rr", "precision", "recall", "judged", "query"}:
        raise HTTPException(400, "bad sort field")
    # .get: runs saved before a metric existed lack it
    rows = sorted(rows, key=lambda r: r.get(sort, 0), reverse=(order == "desc"))
    start = (page - 1) * size
    return {"summary": run["summary"], "total": len(rows), "page": page, "size": size,
            "rows": rows[start:start + size]}


def _run_eval(variant: str, limit: int | None, split: str | None):
    eval_job.update(state="running", error=None, summary=None)
    try:
        eval_job.update(state="done", summary=runner.evaluate(es, variant, limit, split))
    except Exception as e:
        eval_job.update(state="failed", error=repr(e))


@app.post("/eval/run", status_code=202)
def start_eval(variant: str = "lexical", limit: int | None = Query(None, ge=100),
               split: str | None = Query(None, pattern="^(all|train|test)$")):
    if eval_job["state"] == "running":
        raise HTTPException(409, "evaluation already running")
    if variant not in runner.VARIANTS:
        raise HTTPException(400, f"variant must be one of {runner.VARIANTS}")
    mode, rerank = runner.parse_variant(variant)
    if rerank and not reranker.is_trained(mode):
        raise HTTPException(409, f"train the re-ranker first: "
                                 f"uv run python -m search_backend.rerank.train --retriever {mode}")
    threading.Thread(target=_run_eval, args=(variant, limit, split), daemon=True).start()
    return eval_job
