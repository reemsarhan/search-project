import math

import pytest

from search_backend.eval import metrics as m

LABELS = {"a": "E", "b": "S", "c": "I", "d": "E"}


def test_ndcg_perfect_order_is_one():
    assert m.ndcg_at_k(["a", "d", "b", "c"], LABELS) == pytest.approx(1.0)


def test_ndcg_worse_order_scores_lower():
    assert m.ndcg_at_k(["c", "b", "a", "d"], LABELS) < m.ndcg_at_k(["a", "c", "b", "d"], LABELS)


def test_ndcg_by_hand():
    # got: E at rank 2 only. ideal: E,E,S
    got = 1 / math.log2(3)
    ideal = 1 + 1 / math.log2(3) + 0.1 / 2
    assert m.ndcg_at_k(["x", "a"], LABELS) == pytest.approx(got / ideal)


def test_reciprocal_rank():
    assert m.reciprocal_rank(["c", "b", "a"], LABELS) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["c", "b"], LABELS) == 0.0


def test_precision_divides_by_k_even_for_short_lists():
    assert m.precision_at_k(["a", "d"], LABELS, k=10) == pytest.approx(0.2)


def test_recall():
    assert m.recall_at_k(["a", "x"], LABELS) == pytest.approx(0.5)


def test_unlabeled_counts_as_zero_but_shows_in_judged():
    assert m.ndcg_at_k(["x", "y"], LABELS) == 0.0
    assert m.judged_at_k(["a", "x"], LABELS) == pytest.approx(0.5)
