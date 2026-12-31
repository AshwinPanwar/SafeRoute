from pathlib import Path

import pytest

from app.rag.chunking import approximate_token_counts, chunk_document
from app.rag.extraction import MARKDOWN, extract
from app.rag.ingestion import SAMPLES
from evals import run
from evals.metrics import Label, Query, QuerySet, label_ranks, recall_at, reciprocal_rank, summarise

EVALS = Path(run.__file__).parent


def test_metrics():
    assert recall_at(3, [1, 4]) == 0.5
    assert recall_at(5, [None]) == 0
    assert reciprocal_rank([4, 2]) == 0.5
    assert reciprocal_rank([11, None]) == 0
    summary = summarise([[1], [None], [2, 9]])
    assert summary == {"recall@1": 0.333, "recall@3": 0.5, "recall@5": 0.5, "mrr@10": 0.5}


def test_a_label_needs_the_right_document_and_quote():
    query = Query(
        id="q", category="c", query="?", relevant=[Label(document="a.md", quote="two words")]
    )
    results = [("b.md", "two words"), ("a.md", "other"), ("a.md", "has two\n  words here")]
    assert label_ranks(query, results) == [3]


@pytest.mark.parametrize("target", [500, 60])
def test_labels_survive_a_change_of_chunk_size(target):
    queries = QuerySet.model_validate_json((EVALS / "queries.json").read_text())
    assert len(queries.queries) >= 45
    assert len({q.id for q in queries.queries}) == len(queries.queries)
    chunks = []
    for path in [*SAMPLES.glob("*.md"), *(EVALS / "corpus").glob("*.md")]:
        document = extract(MARKDOWN, path.read_bytes())
        found = chunk_document(
            document,
            MARKDOWN,
            count_tokens=approximate_token_counts,
            target_tokens=target,
            overlap_tokens=target // 5,
        )
        chunks += [(path.name, chunk.text) for chunk in found]
    assert len(chunks) >= 100
    run.check_labels(queries, chunks)


def test_a_label_without_a_chunk_stops_the_evaluation():
    query = Query(id="q1", category="c", query="?", relevant=[Label(document="a", quote="b")])
    queries = QuerySet(version=1, description="", queries=[query])
    with pytest.raises(RuntimeError, match="q1"):
        run.check_labels(queries, [("a", "something else")])
