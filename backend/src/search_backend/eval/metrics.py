"""Search-quality metrics for ONE query. The runner averages them over all queries.

Inputs:
  ranked  : product ids our engine returned, best first
  labels  : {product_id: "E"|"S"|"C"|"I"} for the products judged for this query
A returned product with no label is treated as gain 0 (unjudged). `judged_at_k`
says how often that happened: if it is low, every other metric is a lower bound.
"""

import math

# Graded relevance from the ESCI paper: a substitute is worth a little, a complement
# almost nothing. Used by NDCG, which rewards partial relevance.
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
# Binary relevance for MRR / precision / recall: only Exact counts as a hit.
RELEVANT = {"E"}


def dcg(gains: list[float]) -> float:
    """Discounted cumulative gain: a hit at rank 1 counts fully, rank 2 counts
    1/log2(3)=0.63, rank 10 counts 1/log2(11)=0.29. Position matters."""
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """Our DCG divided by the best DCG possible for this query (all judged products
    sorted by gain). 1.0 = perfect ordering; 0 = nothing useful in the top k."""
    got = [GAIN.get(labels.get(pid), 0.0) for pid in ranked[:k]]
    ideal = sorted((GAIN[l] for l in labels.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(got) / best if best > 0 else 0.0


def ndcg_judged_at_k(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """NDCG on the "condensed" list: unlabeled products are removed BEFORE taking the
    top k (Sakai 2007). It only asks "are the judged products in the right order?",
    so it can't be raised by pushing labeled products up past unlabeled ones.
    Needed in Phase 2: the click history is richer for labeled products than for
    unlabeled ones, which plain NDCG would reward."""
    return ndcg_at_k([pid for pid in ranked if pid in labels], labels, k)


def reciprocal_rank(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """1 / rank of the first Exact product (within k). First result exact -> 1.0,
    third -> 0.33, none -> 0. "How far does the user scroll to the first good hit?" """
    for rank, pid in enumerate(ranked[:k], start=1):
        if labels.get(pid) in RELEVANT:
            return 1.0 / rank
    return 0.0


def precision_at_k(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """Share of the top k that is Exact. "How much of the first page is right?"
    Divides by k even if fewer results came back: a short page is not a better page."""
    return sum(labels.get(pid) in RELEVANT for pid in ranked[:k]) / k


def recall_at_k(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """Share of all Exact products for this query that made it into the top k.
    "Of everything we should have shown, how much did we show?" """
    relevant = {pid for pid, l in labels.items() if l in RELEVANT}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def judged_at_k(ranked: list[str], labels: dict[str, str], k: int = 10) -> float:
    """Share of the top k that has ANY label. Not a quality metric: a confidence
    gauge for the others."""
    top = ranked[:k]
    return sum(pid in labels for pid in top) / len(top) if top else 0.0


def has_relevant(labels: dict[str, str]) -> bool:
    return any(l in RELEVANT for l in labels.values())
