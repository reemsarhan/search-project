import pytest

from search_backend.eval import metrics as m
from search_backend.eval.split import in_split, is_test
from search_backend.search.hybrid import rrf


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists, "a" and "c" are 1st in only one: agreement wins.
    fused = [p for p, _ in rrf(["a", "b"], ["c", "b"])]
    assert fused[0] == "b"


def test_rrf_score_by_hand():
    scores = dict(rrf(["a", "b"], ["b"], k=60))
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_ndcg_judged_ignores_unlabeled():
    labels = {"a": "E", "b": "S"}
    # Unlabeled "x", "y" in front: plain NDCG drops, judged NDCG doesn't care.
    assert m.ndcg_judged_at_k(["x", "y", "a", "b"], labels) == pytest.approx(1.0)
    assert m.ndcg_at_k(["x", "y", "a", "b"], labels) < 1.0
    # ...but it still punishes a wrong order among judged products.
    assert m.ndcg_judged_at_k(["b", "a"], labels) < 1.0


def test_split_is_disjoint_and_about_20_percent():
    ids = range(1, 10_001)
    test = [q for q in ids if is_test(q)]
    assert len(test) == 2000
    assert not any(in_split(q, "train") for q in test)
    assert all(in_split(q, "all") for q in ids)
