import pytest

from mind_recsys.metrics import mrr, ndcg_at_k, recall_at_k


def test_ranking_metrics_reward_earlier_relevant_items():
    assert mrr([0, 1, 0]) == pytest.approx(0.5)
    assert ndcg_at_k([1, 0, 0], 3) > ndcg_at_k([0, 0, 1], 3)
    assert recall_at_k(["a", "b", "c"], {"b", "x"}, 2) == pytest.approx(0.5)


def test_empty_relevance_is_defined():
    assert recall_at_k(["a"], set(), 1) == 0.0
    assert ndcg_at_k([0, 0], 2) == 0.0

