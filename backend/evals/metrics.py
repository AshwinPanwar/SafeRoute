"""Ranking metrics over labelled queries."""

import re
from collections.abc import Sequence
from statistics import mean

from pydantic import BaseModel, Field


class Label(BaseModel):
    document: str
    quote: str

    def matches(self, filename: str, text: str) -> bool:
        return filename == self.document and _normalise(self.quote) in _normalise(text)


class Query(BaseModel):
    id: str
    category: str
    query: str
    relevant: list[Label] = Field(min_length=1)


class QuerySet(BaseModel):
    version: int
    description: str
    queries: list[Query]


def label_ranks(query: Query, results: Sequence[tuple[str, str]]) -> list[int | None]:
    """The 1-based rank at which each label is first found, given (filename, text) results."""
    return [
        next((i for i, result in enumerate(results, 1) if label.matches(*result)), None)
        for label in query.relevant
    ]


def recall_at(k: int, ranks: Sequence[int | None]) -> float:
    return mean(rank is not None and rank <= k for rank in ranks)


def reciprocal_rank(ranks: Sequence[int | None], cutoff: int = 10) -> float:
    found = [rank for rank in ranks if rank is not None and rank <= cutoff]
    return 1 / min(found) if found else 0.0


def summarise(all_ranks: Sequence[Sequence[int | None]]) -> dict[str, float]:
    """Averages over queries, so a query with two labels counts as much as one with a single."""
    return {
        **{f"recall@{k}": round(mean(recall_at(k, r) for r in all_ranks), 3) for k in (1, 3, 5)},
        "mrr@10": round(mean(reciprocal_rank(r) for r in all_ranks), 3),
    }


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text)
