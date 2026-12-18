# Search Project

An e-commerce search engine built on a query-product dataset (Amazon ESCI + SQID):
Elasticsearch for search, a FastAPI backend, a Next.js frontend.

| Phase | What | Status |
|---|---|---|
| 1. Foundation | Indexing, browse + product pages, lexical (BM25) search, evaluation dashboard | ✅ |
| 2. Re-ranker | Re-rank search results with the interaction history | ✅ |
| 3. Semantic | Embeddings + hybrid (lexical + vector) search | ✅ |

Phase 3 is described before Phase 2 below: the re-ranker sits on top of either
retriever, lexical or hybrid.

## How it works

### The parts

```mermaid
flowchart LR
    data[("data/*.parquet<br/>181,628 products<br/>26,925 labeled queries")]
    fe["Frontend · Next.js<br/>localhost:3000<br/>browse, product, indexing, dashboard"]
    be["Backend · FastAPI<br/>localhost:8000<br/>builds queries, runs jobs"]
    es[("Elasticsearch · Docker<br/>localhost:9200<br/>stores the index, runs searches")]
    kb["Kibana · Docker<br/>localhost:5601<br/>look inside Elasticsearch"]
    runs[("backend/runs/*.json<br/>evaluation results")]
    emb[("data/embeddings/*.npz<br/>product vectors (cache)")]
    models[("backend/models/*.joblib<br/>trained re-rankers")]

    fe -- "HTTP: /search, /index, /eval" --> be
    be -- "search, kNN, bulk index" --> es
    be -- "reads" --> data
    be -- "writes" --> runs
    be -- "reads / writes" --> emb
    be -- "loads" --> models
    kb --> es
```

The browser never talks to Elasticsearch directly: the backend keeps the search logic
in one place and only exposes safe actions.

### 1. Indexing: building the inverted index once, before any search

```mermaid
flowchart LR
    A["products.parquet<br/>+ cached embeddings"] --> B["indexer.py<br/>read rows, clean empty values"]
    B --> C["create a new index<br/>with mapping.py:<br/>field types + english analyzer"]
    C --> D["bulk send<br/>1,000 products per request<br/>refresh paused"]
    D --> E["Elasticsearch analyzes text<br/>and builds the inverted index"]
    E --> F["refresh once:<br/>all 181,628 products searchable"]
    F --> G["switch the alias 'products'<br/>to the new index, delete the old"]
```

Each rebuild writes a new index (`products-<timestamp>`) and searches go through
the **alias** `products`, so the site keeps serving the previous index until the
new one is complete, and a failed rebuild leaves the old one in place.

The analyzer turns text into terms, and the same analyzer runs on the query, so
"Running Shoes" and "running shoe" meet on the same terms:

```mermaid
flowchart LR
    T["'Women's Running Shoes for Walking'"] --> L["lowercase"] --> S["drop stop words<br/>'for'"] --> St["stem<br/>running→run, shoes→shoe"] --> R["women · run · shoe · walk"]
```

Elasticsearch stores, per term, the list of products that contain it, so a search
looks up a few words instead of reading every product:

```mermaid
flowchart LR
    subgraph Products
        P1["1: Red Running Shoes"]
        P2["2: Blue Running Shirt"]
        P3["3: Red Dress"]
    end
    subgraph Index["Inverted index"]
        red["red → 1, 3"]
        run["run → 1, 2"]
        shoe["shoe → 1"]
        shirt["shirt → 2"]
        dress["dress → 3"]
        blue["blue → 2"]
    end
    Products --> Index
```

### 2. Searching: what happens when you type a query

```mermaid
sequenceDiagram
    actor U as You
    participant FE as Frontend :3000
    participant BE as Backend :8000<br/>api.py + lexical.py
    participant ES as Elasticsearch :9200

    U->>FE: type "nike running shoes", click a brand
    FE->>BE: GET /search?q=...&brand=nike
    BE->>BE: build bool query<br/>must: multi_match title^3 brand^2 ...<br/>+ fuzziness for typos<br/>filter: brand.keyword = nike
    BE->>ES: es.search(query + facet aggregations)
    ES->>ES: look up terms in the inverted index<br/>score matches with BM25, sort<br/>count brands and colors
    ES-->>BE: top 24 hits, total, facet counts
    BE-->>FE: results + facets + the query that was sent
    FE-->>U: product grid and sidebar
```

`must` decides what matches and how it is scored; `filter` only narrows the results
and never changes the order.

### 3. Evaluation: marking the search against an answer key

```mermaid
flowchart TD
    Q[("query_product_pairs.parquet<br/>26,925 queries, each with<br/>~9 products labeled E / S / C / I")] --> L["runner.py:<br/>for each query"]
    L --> S["search it with the SAME query code<br/>as the website: top 10"]
    S --> M["metrics.py: compare to the labels<br/>NDCG · MRR · precision · recall · judged"]
    M --> A["average over all queries"]
    A --> F[("backend/runs/&lt;time&gt;_lexical.json")]
    F --> D["Dashboard page:<br/>summary + worst queries first"]
```

The loop used to tune the search:

```mermaid
flowchart LR
    R["run evaluation<br/>NDCG 0.254"] --> C["change one thing<br/>boost, analyzer, fuzziness"] --> R2["run evaluation again"]
    R2 -->|"NDCG up"| K["keep it"]
    R2 -->|"NDCG down"| U["undo it"]
    K --> C
    U --> C
```

Labels: **E** exact, **S** substitute, **C** complement, **I** irrelevant. NDCG gives
E = 1, S = 0.1, C = 0.01, and counts a good product more the higher it is ranked.

### 4. Semantic search (Phase 3): matching meaning, not words

BM25 only finds products that share words with the query: "couch" never finds a
title that only says "sofa". An embedding model turns a text into a vector (384
numbers) so that texts with similar meaning land close together.

```mermaid
flowchart LR
    P["product: title + brand + color"] --> M1["bge-small-en-v1.5<br/>(once, at indexing)"] --> V1["384-number vector<br/>dense_vector field, HNSW graph"]
    Q["query: 'couch for small apartment'"] --> M2["same model<br/>(each search, ~10 ms)"] --> V2["query vector"]
    V2 --> K["kNN: the 100 closest<br/>product vectors (cosine)"]
    V1 --> K
```

- **Model**: `BAAI/bge-small-en-v1.5`, small enough to embed all 181,628 products in
  ~2 minutes on an Apple-silicon GPU. Queries get an instruction prefix, products don't.
- **Cache**: the vectors are saved to `data/embeddings/bge-small-en-v1.5.npz`, so
  reindexing doesn't recompute them. Delete the file after changing what a product's
  text contains (`semantic.product_text`).
- **Index**: a `dense_vector` field with an **HNSW** graph (each vector linked to its
  near neighbours, so a search visits a few hundred nodes, not all 181k) and `int8`
  quantization (one byte per number: 4x less memory, nearly the same ranking).
- **kNN** returns the `k` nearest neighbours, not "every match": semantic search
  always returns something, even for nonsense. Facet filters are applied during the
  graph search, so you still get `k` results that match them.

### 5. Hybrid search: both lists, fused by rank

Lexical is precise on exact words (brands, model numbers, sizes), semantic on
meaning and synonyms. Hybrid runs both and merges them with **Reciprocal Rank Fusion**:

```
rrf(product) = Σ over the two lists  1 / (60 + rank in that list)
```

```mermaid
flowchart LR
    Q["query"] --> L["BM25 top 100"]
    Q --> S["kNN top 100"]
    L --> F["RRF: products near the top<br/>of BOTH lists win"]
    S --> F
    F --> R["top 100 → page"]
```

RRF uses positions only, so it doesn't need BM25 scores (unbounded) and cosine
scores (0.6–0.9) on the same scale. Elasticsearch has RRF built in, but on 8.x it
needs a paid license, so the backend does it in Python (`search/hybrid.py`, 10 lines),
with both searches in one `_msearch` call.

### 6. Re-ranker (Phase 2): learning from what users did

Two-stage ranking: retrieval finds 100 candidates cheaply, then a model re-orders
just those with richer signals, here the interaction log (impressions, clicks,
wishlists, purchases per query–product pair).

```mermaid
flowchart LR
    Q["query"] --> S1["stage 1: lexical or hybrid<br/>top 100 candidates"]
    S1 --> F["features per candidate"]
    H[("interactions.parquet<br/>1.85M query-product rows")] --> F
    F --> M["gradient-boosted trees<br/>predict the label's gain"]
    M --> R["sorted by prediction → page"]
```

Features (`rerank/features.py`):

| Feature | Meaning |
|---|---|
| `stage1_rank`, `stage1_score_rel` | where retrieval put it, and its score relative to the best |
| `q_*` (query–product) | CTR, wishlist rate, purchase rate, impressions **for this query**; missing if the query was never seen |
| `p_*` (product) | the same, over **all** queries: popularity, available for new queries too |

Every rate is smoothed toward the catalog average (a prior worth 100 impressions),
so 1 click in 2 impressions doesn't count as a 50% CTR.

**Training** (`rerank/train.py`): for each training query, take the top 100 and
learn to predict each judged candidate's gain (E=1, S=0.1, C=0.01, I=0) with
scikit-learn's `HistGradientBoostingRegressor`. Trees need no feature scaling,
find thresholds on their own, and handle missing values. For 30% of training
queries the query history is hidden, so the model also learns to rank queries it
has never seen, falling back on product popularity.

**Evaluating it fairly** needs three precautions:

1. **Train/test split by query** (`eval/split.py`): `query_id % 5 == 0` is test
   (20%). Re-rank runs are scored on test queries only; compare them with
   lexical/hybrid runs on the same split.
2. **A label-coverage bias**: every labeled pair has interaction history, but only
   ~58% of unlabeled BM25 candidates do. A model trained with unlabeled candidates as
   "gain 0" would learn "has history → labeled → push up", which raises NDCG (where
   unlabeled = 0) without ranking better. So the model trains on judged candidates
   only, and the dashboard adds **Judged NDCG@10**: NDCG after removing unlabeled
   products from the list, so only the order of judged products counts.
3. **The `-noquery` variants** hide the query's own history, as for a brand-new
   query: they show how much comes from popularity alone. It turned out to be
   negative (see results), so **the site re-ranks only queries with interaction
   history**; a new query keeps the stage-1 order.

## Run it

```bash
# 1. data: put the three parquet files in data/
#    products.parquet, query_product_pairs.parquet, interactions.parquet

# 2. Elasticsearch (:9200) and Kibana (:5601)
docker compose up -d

# 3. backend (:8000, Swagger UI at /docs, / redirects there)
cd backend
uv run python -m search_backend.indexing.indexer      # or the Indexing page
#   embeds every product first (~2 min the first time, cached in data/embeddings/)
uv run uvicorn search_backend.api:app --reload --port 8000

# 4. re-ranker (Phase 2): train once per retriever, ~a few minutes each
uv run python -m search_backend.rerank.train --retriever lexical
uv run python -m search_backend.rerank.train --retriever hybrid

# 5. frontend (:3000): pick Lexical / Semantic / Hybrid and tick "Re-rank" above the results
cd frontend && npm install && npm run dev

# evaluation from the command line (or the Evaluation page)
cd backend && uv run python -m search_backend.eval.runner --variant lexical [--limit 2000] [--split test]
#   variants: lexical  semantic  hybrid  lexical+rerank  hybrid+rerank
#             lexical+rerank-noquery  hybrid+rerank-noquery
#   re-rank variants always run on --split test (the queries the model never saw)
cd backend && uv run pytest
```

Search API: `GET /search?q=...&mode=lexical|semantic|hybrid&rerank=true`.
`GET /search/capabilities` says which modes are ready (embeddings indexed, re-rankers trained).

Docker needs memory: Elasticsearch has a 2 GB heap, and the HNSW graph lives in the
page cache outside it. If Docker runs in a VM (Docker/Rancher Desktop), give it
at least 4 GB, and don't quit it during indexing: unflushed documents are lost.

## Where things are

| Path | What |
|---|---|
| `backend/src/search_backend/indexing/mapping.py` | Index settings + mapping: analyzers, field types, facets |
| `backend/src/search_backend/indexing/indexer.py` | Bulk indexing flow and progress |
| `backend/src/search_backend/search/lexical.py` | The Elasticsearch query (BM25, boosts, fuzziness, filters, facets) |
| `backend/src/search_backend/search/semantic.py` | Embedding model, product text, vector cache, the kNN query |
| `backend/src/search_backend/search/hybrid.py` | Reciprocal Rank Fusion |
| `backend/src/search_backend/search/engine.py` | One entry point for every mode (+ re-rank), used by the API and the evaluation |
| `backend/src/search_backend/rerank/features.py` | Interaction history → smoothed features |
| `backend/src/search_backend/rerank/train.py` | Trains the re-ranker, saves `backend/models/*.joblib` |
| `backend/src/search_backend/rerank/model.py` | Loads a model and re-orders candidates at search time |
| `backend/src/search_backend/eval/split.py` | Train/test split of the queries |
| `backend/src/search_backend/eval/metrics.py` | NDCG, judged NDCG, MRR, precision, recall, judged@k |
| `backend/src/search_backend/eval/runner.py` | Runs every labeled query, saves `backend/runs/*.json` |
| `backend/src/search_backend/api.py` | HTTP API |
| `frontend/src/app/` | Pages: browse (`/`, with mode + re-rank controls), product, indexing, dashboard (variant picker, all-runs table) |

## Phase 1 results (all 26,925 labeled queries)

| NDCG@10 | MRR@10 | P@10 | R@10 | Judged@10 | Zero results |
|---|---|---|---|---|---|
| 0.254 | 0.393 | 0.119 | 0.306 | 0.230 | 4.5% |

Only ~23% of returned products carry a label, and unlabeled ones count as 0, so these
numbers are a lower bound. Typo tolerance (`fuzziness: AUTO:4,8`) halved zero-result
queries (8.8% -> 5.3% on a 5k sample) at equal NDCG; plain `AUTO` cut them to 2.8% but
lowered NDCG.

## Phase 2 + 3 results (test split: the 20% of queries the re-ranker never saw)

All on the same 5,385 test queries (`query_id % 5 == 0`), top 10:

| Variant | NDCG@10 | Judged NDCG@10 | MRR@10 | P@10 | R@10 | Zero results |
|---|---|---|---|---|---|---|
| Lexical (BM25), Phase 1 | 0.254 | 0.312 | 0.391 | 0.122 | 0.307 | 4.3% |
| Semantic (kNN) | 0.274 | 0.338 | 0.408 | 0.130 | 0.326 | 0% |
| **Hybrid (RRF)** | **0.293** | **0.363** | 0.436 | **0.138** | **0.355** | 0% |
| Lexical + re-rank | 0.263 | 0.332 | **0.439** | 0.130 | 0.316 | 4.3% |
| Lexical + re-rank, no query history | 0.230 | 0.291 | 0.380 | 0.108 | 0.276 | 4.3% |
| Hybrid + re-rank | _pending_ | | | | | |

What the numbers say:

- **Semantic alone beats BM25** on every metric (+8% NDCG) and never returns nothing:
  kNN always has nearest neighbours. (The flip side: it also returns *something*
  for nonsense queries.)
- **Hybrid is the best retriever**, +15% NDCG over BM25 and better than either
  list alone: products both methods agree on are usually right.
- **The re-ranker helps where users have spoken**: with the query's own history,
  MRR rises 0.391 → 0.439 (the first exact product moves up) and judged NDCG
  0.312 → 0.332, so the gain is real ordering, not the label-coverage bias.
- **Popularity alone hurts**: without the query's own history the re-ranker scores
  *below* BM25 (0.230). Being popular in general doesn't make a product right for
  this query. So the site re-ranks only queries that have interaction history and
  keeps the stage-1 order for new ones ("Show query" says which happened).
- Precision and recall are capped by stage 1: the re-ranker only reorders the top
  100, which contain 53% of a query's Exact products.

Re-rank variants run on the test split only; the re-ranker was trained on the other
21,537 queries, using judged candidates only (see "Evaluating it fairly" above).

## Data notes

- 181,628 products: half have no description, 30% no color; titles carry the search.
- 26,925 queries, ~9 labeled products each: E 41%, S 36%, I 18%, C 4%.
- Interactions (1.85M rows) correlate with labels: CTR E 6.5%, S 5.1%, C 4.0%, I 2.9%.
  Keep that in mind when evaluating a click-based re-ranker in Phase 2.
- Interaction coverage is biased toward labeled pairs: 100% of labeled candidates in
  the BM25 top 100 have a history row, against 58% of unlabeled ones (1,000-query
  sample). Hence the judged-only training and the Judged NDCG metric.
- Lexical retrieval finds 31% of a query's Exact products in the top 10 and 53% in
  the top 100: the re-ranker can only reorder what stage 1 retrieved.
