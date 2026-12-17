"""Train / test split of the labeled queries, by query: 80% train, 20% test.

Anything LEARNED from the labels (the Phase 2 re-ranker) is trained on `train`
queries and must be evaluated on `test` queries only: scored on the queries it
learned from, a model looks better than it is. Splitting by query (not by row)
also keeps all products of one query on the same side.
Deterministic (no randomness, no file): the same query is always on the same side.
"""


def is_test(query_id: int) -> bool:
    return query_id % 5 == 0


def in_split(query_id: int, split: str) -> bool:
    if split == "all":
        return True
    return is_test(query_id) == (split == "test")
