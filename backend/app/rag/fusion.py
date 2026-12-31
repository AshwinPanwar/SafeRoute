"""Reciprocal Rank Fusion."""

import math
from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[T: Hashable](
    rankings: Sequence[Sequence[T]], k: int = 60
) -> list[tuple[T, float]]:
    """Merge rankings, best first, with score(d) = sum of 1 / (k + rank_i(d)).

    Ties go to the item with the better rank in the earlier ranking. Two items cannot share a rank
    in one ranking, so the order never depends on input hashing or on database ids.
    """
    ranks: dict[T, list[float]] = {}
    for index, ranking in enumerate(rankings):
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            ranks.setdefault(item, [math.inf] * len(rankings))[index] = rank
    # fsum gives the same total whichever ranking supplied which rank, so real ties compare equal.
    scores = {item: math.fsum(1 / (k + r) for r in rs) for item, rs in ranks.items()}
    ordered = sorted(ranks, key=lambda item: (-scores[item], ranks[item]))
    return [(item, scores[item]) for item in ordered]
