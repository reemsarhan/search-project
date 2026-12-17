"""Features for the re-ranker, from the interaction history (impressions, clicks,
wishlists, purchases per query-product pair).

Two kinds of history:
  query-product  "for THIS query, how did people react to this product?"
                 the strongest signal, but only exists for queries seen before
  product        "how do people react to this product, over all queries?"
                 exists for (nearly) every product, so it also helps new queries

Raw rates lie for small counts: 1 click out of 2 impressions is not a 50% CTR.
Every rate is smoothed toward the catalog-wide average (a Bayesian prior worth
PRIOR_IMPRESSIONS impressions): a product needs many impressions before its own
numbers outweigh the average.

    smoothed_ctr = (clicks + PRIOR_IMPRESSIONS * avg_ctr) / (impressions + PRIOR_IMPRESSIONS)
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from ..indexing.indexer import DATA_DIR

PRIOR_IMPRESSIONS = 100
EVENTS = ["clicks", "wishlists", "purchases"]

FEATURES = [
    "stage1_rank",        # position from the first stage (BM25 / hybrid): 1 = top
    "stage1_score_rel",   # first-stage score / best score of that query
    "q_log_impressions",  # query-product history: NaN when the query was never seen
    "q_ctr", "q_wishlist_rate", "q_purchase_rate",
    "p_log_impressions",  # product history, all queries together
    "p_ctr", "p_wishlist_rate", "p_purchase_rate",
]


def normalize_query(q: str) -> str:
    return " ".join(q.lower().split())


class History:
    """The interaction log, loaded once (~3s, ~300 MB) and indexed for lookups."""

    def __init__(self):
        cols = ["query_id", "product_id", "impressions", *EVENTS]
        log = pd.read_parquet(DATA_DIR / "interactions.parquet", columns=cols)
        totals = log[["impressions", *EVENTS]].sum()
        self.prior = {e: totals[e] / totals["impressions"] for e in EVENTS}

        # query-product counts, sorted by query so one query's rows are one slice
        self.qp = log.set_index(["query_id", "product_id"]).sort_index()
        self.prod = log.groupby("product_id")[["impressions", *EVENTS]].sum()

        pairs = pd.read_parquet(DATA_DIR / "query_product_pairs.parquet",
                                columns=["query_id", "query"]).drop_duplicates("query_id")
        self.query_ids = {normalize_query(q): int(i) for i, q in zip(pairs.query_id, pairs["query"])}

    def query_id(self, q: str) -> int | None:
        """A typed query only has history if exactly this query was seen before."""
        return self.query_ids.get(normalize_query(q))

    def _rates(self, counts: pd.DataFrame) -> np.ndarray:
        imp = counts["impressions"].to_numpy(float)
        cols = [np.log1p(imp)]
        for e in EVENTS:
            cols.append((counts[e].to_numpy(float) + PRIOR_IMPRESSIONS * self.prior[e])
                        / (imp + PRIOR_IMPRESSIONS))
        return np.column_stack(cols)

    def features(self, query_id: int | None, product_ids: list[str],
                 stage1_scores: list[float]) -> np.ndarray:
        """One row per candidate, columns = FEATURES. query_id=None: no query history."""
        n = len(product_ids)
        scores = np.asarray(stage1_scores, float)
        top = scores.max() if n and scores.max() > 0 else 1.0
        stage1 = np.column_stack([np.arange(1, n + 1), scores / top])

        if query_id is not None and query_id in self.qp.index.levels[0]:
            rows = self.qp.loc[query_id].reindex(product_ids, fill_value=0)
            q_feats = self._rates(rows)       # never shown for this query -> 0 impressions
        else:
            q_feats = np.full((n, 4), np.nan)  # unknown query: the model must do without

        p_feats = self._rates(self.prod.reindex(product_ids, fill_value=0))
        return np.hstack([stage1, q_feats, p_feats])


@lru_cache(maxsize=1)
def history() -> History:
    return History()
