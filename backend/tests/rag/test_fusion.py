import pytest

from app.rag.fusion import reciprocal_rank_fusion


def test_scores_follow_the_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})


def test_agreement_beats_a_single_first_place():
    order = [item for item, _ in reciprocal_rank_fusion([["a", "b"], ["c", "b"]])]
    assert order[0] == "b"


def test_ties_prefer_the_earlier_ranking():
    # a and b swap ranks, so their scores are equal; c and d are both third.
    for _ in range(3):
        order = [x for x, _ in reciprocal_rank_fusion([["b", "a", "d"], ["a", "b", "c"]])]
        assert order == ["b", "a", "d", "c"]


def test_edge_cases():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert [x for x, _ in reciprocal_rank_fusion([["a", "b"], []])] == ["a", "b"]
    assert reciprocal_rank_fusion([["a", "a"]]) == [("a", 1 / 61)]
