# Search Project

An e-commerce search engine built on a query-product dataset (Amazon ESCI + SQID):
Elasticsearch for search, a FastAPI backend, a Next.js frontend.

| Phase | What | Status |
|---|---|---|
| 1. Foundation | Indexing, browse + product pages, lexical (BM25) search, evaluation dashboard | ✅ |
| 2. Re-ranker | Re-rank search results with the interaction history | — |
| 3. Semantic | Embeddings + hybrid (lexical + vector) search | — |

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

    fe -- "HTTP: /search, /index, /eval" --> be
    be -- "search, bulk index" --> es
    be -- "reads" --> data
    be -- "writes" --> runs
    kb --> es
```

The browser never talks to Elasticsearch directly: the backend keeps the search logic
in one place and only exposes safe actions.

### 1. Indexing: building the inverted index once, before any search

```mermaid
flowchart LR
    A["products.parquet"] --> B["indexer.py<br/>read rows, clean empty values"]
    B --> C["delete + create index<br/>with mapping.py:<br/>field types + english analyzer"]
    C --> D["bulk send<br/>1,000 products per request<br/>refresh paused"]
    D --> E["Elasticsearch analyzes text<br/>and builds the inverted index"]
    E --> F["refresh once:<br/>all 181,628 products searchable"]
```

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

## Run it

```bash
# 1. data: put the three parquet files in data/
#    products.parquet, query_product_pairs.parquet, interactions.parquet

# 2. Elasticsearch (:9200) and Kibana (:5601)
docker compose up -d

# 3. backend (:8000, API docs at /docs)
cd backend
uv run python -m search_backend.indexing.indexer      # or the Indexing page
uv run uvicorn search_backend.api:app --reload --port 8000

# 4. frontend (:3000)
cd frontend && npm install && npm run dev

# evaluation from the command line (or the Evaluation page)
cd backend && uv run python -m search_backend.eval.runner --variant lexical [--limit 2000]
cd backend && uv run pytest
```

## Where things are

| Path | What |
|---|---|
| `backend/src/search_backend/indexing/mapping.py` | Index settings + mapping: analyzers, field types, facets |
| `backend/src/search_backend/indexing/indexer.py` | Bulk indexing flow and progress |
| `backend/src/search_backend/search/lexical.py` | The Elasticsearch query (BM25, boosts, fuzziness, filters, facets) |
| `backend/src/search_backend/eval/metrics.py` | NDCG, MRR, precision, recall, judged@k |
| `backend/src/search_backend/eval/runner.py` | Runs every labeled query, saves `backend/runs/*.json` |
| `backend/src/search_backend/api.py` | HTTP API |
| `frontend/src/app/` | Pages: browse (`/`), product, indexing, dashboard |

## Phase 1 results (all 26,925 labeled queries)

| NDCG@10 | MRR@10 | P@10 | R@10 | Judged@10 | Zero results |
|---|---|---|---|---|---|
| 0.254 | 0.393 | 0.119 | 0.306 | 0.230 | 4.5% |

Only ~23% of returned products carry a label, and unlabeled ones count as 0, so these
numbers are a lower bound. Typo tolerance (`fuzziness: AUTO:4,8`) halved zero-result
queries (8.8% -> 5.3% on a 5k sample) at equal NDCG; plain `AUTO` cut them to 2.8% but
lowered NDCG.

## Data notes

- 181,628 products: half have no description, 30% no color; titles carry the search.
- 26,925 queries, ~9 labeled products each: E 41%, S 36%, I 18%, C 4%.
- Interactions (1.85M rows) correlate with labels: CTR E 6.5%, S 5.1%, C 4.0%, I 2.9%.
  Keep that in mind when evaluating a click-based re-ranker in Phase 2.
