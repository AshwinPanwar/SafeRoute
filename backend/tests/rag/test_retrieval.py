import pytest

from app.rag.embeddings import HashEmbedder
from app.rag.keywords import parse_query
from app.rag.service import RetrievalService
from tests.rag.helpers import ingest

RUNBOOK = """# Errors

## ERR-4012

Carrier label rejected. Check the postcode, then resend.

## ERR-4021

Payment capture timed out. Check the payment queue.

## Others

The error check error check error check queue covers every error. See ERR-5001/ERR-5002.
Version v2.3.1 sets retry_max_attempts and ships order #A-1029. Order #B-1029 was cancelled.
Part PB-200-XL and tracking id NW-TRK-0045 (see config/app.yaml and v2.3.10).
"""


async def test_hybrid_reports_both_ranks(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    result = await retrieval.search(user_id, "ERR-4012 carrier label", top_k=3)
    top = result.chunks[0]
    assert top.heading == "Errors > ERR-4012"
    assert (top.vector_rank, top.keyword_rank) == (1, 1)
    assert top.score == pytest.approx(2 / 61)
    assert not result.degraded


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("ERR-4012", "Carrier label"),
        ("ERR-4021", "Payment capture"),
        ("ERR-5001", "ERR-5001"),
        ("ERR-5002", "ERR-5002"),
        ("v2.3.1", "Version v2.3.1"),
        ("v2.3.10", "v2.3.10"),
        ("retry_max_attempts", "retry_max_attempts"),
        ("#A-1029", "#A-1029"),
        ("PB-200-XL", "PB-200-XL"),
        ("NW-TRK-0045", "NW-TRK-0045"),
        ("config/app.yaml", "config/app.yaml"),
    ],
)
@pytest.mark.parametrize(
    "form", ["{}", "{}.", "{}?", "({}),", '"{}"', "what does {} mean?", "{}'s cause", "`{}`:"]
)
async def test_identifiers_are_found_in_any_form(
    ingestion, retrieval, user_id, identifier, expected, form
):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    for text in (identifier, identifier.lower(), identifier.upper()):
        result = await retrieval.search(user_id, form.format(text), mode="keyword")
        assert expected in result.chunks[0].text


async def test_unicode_hyphen_and_spaced_identifier(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    for query in ("ERR\u20114012", "error 4012"):
        result = await retrieval.search(user_id, query, mode="keyword")
        assert any("Carrier label" in c.text for c in result.chunks)


async def test_near_duplicate_identifiers_do_not_match(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "a.md", "# One\n\nHR-204 covers leave.")
    await ingest(ingestion, user_id, "b.md", "# Two\n\nHR-240 covers travel.")
    await ingest(ingestion, user_id, "c.md", "# Three\n\nIT-204 covers laptops.")
    result = await retrieval.search(user_id, "HR-204", mode="keyword")
    assert [c.filename for c in result.chunks] == ["a.md"]
    assert await _found(retrieval, user_id, "HR-2044") == []


async def test_exact_identifier_outranks_repeated_common_words(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    result = await retrieval.search(
        user_id, "how do I check an error in the queue like ERR-4012", mode="keyword"
    )
    assert "Carrier label" in result.chunks[0].text
    assert 1 < result.chunks[0].score < 2
    assert result.chunks[1].score < 1


async def test_a_question_matches_without_sharing_every_word(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "leave.md", "Staff receive sixteen weeks of parental leave.")
    found = await _found(retrieval, user_id, "How many weeks of leave does a new parent get?")
    assert found == ["leave.md"]


async def _found(retrieval, user_id, query, mode="keyword"):
    return [c.filename for c in (await retrieval.search(user_id, query, mode=mode)).chunks]


@pytest.mark.parametrize(
    "query",
    [
        "'; DROP TABLE chunks; --",
        "a & b | !c <-> d:* (",
        "it's \\' :* 'quoted''",
        "\x00leave\x00 \ud800",
        "%s {0} $1 $$ ::tsquery",
        "!!! ???",
        "the of and",
        "leave " * 5000,
        " ".join(f"w{i} x{i}-{i}" for i in range(2000)),
        "\u4f11\u6687 \U0001f600",
    ],
)
async def test_hostile_queries_are_harmless(ingestion, retrieval, pool, user_id, query):
    await ingest(ingestion, user_id, "leave.md", "Annual leave is 25 days.")
    for mode in ("keyword", "vector", "hybrid"):
        await retrieval.search(user_id, query, mode=mode)
    assert await pool.fetchval("SELECT count(*) FROM chunks") == 1


async def test_blank_query_finds_nothing(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "leave.md", "Annual leave.")
    for mode in ("keyword", "vector", "hybrid"):
        result = await retrieval.search(user_id, " \x00 ", mode=mode)
        assert (result.chunks, result.degraded) == ([], False)


async def test_users_never_see_each_other(ingestion, retrieval, pool, user_id, other_user):
    await ingest(ingestion, user_id, "mine.md", "Zebra ERR-1 is mine.")
    await ingest(ingestion, other_user, "theirs.md", "Zebra ERR-1 is theirs.")
    theirs = await pool.fetchrow(
        "SELECT c.id, c.document_id FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE d.user_id = $1",
        other_user,
    )
    for mode in ("vector", "keyword", "hybrid"):
        assert await _found(retrieval, user_id, "zebra ERR-1", mode) == ["mine.md"]
        # Naming another user's document does not grant access to it.
        result = await retrieval.search(
            user_id, "zebra", mode=mode, document_ids=[theirs["document_id"]]
        )
        assert result.chunks == []
    assert await retrieval.get_section(user_id, theirs["document_id"], theirs["id"]) == []
    assert await retrieval.get_section(other_user, theirs["document_id"], theirs["id"])


async def test_vector_search_is_complete_for_a_small_user_in_a_big_table(
    ingestion, retrieval, pool, user_id, other_user
):
    """An HNSW scan would fill its candidate list with the other user's closer chunks."""
    sections = "\n\n".join(f"# S{i}\n\nzebra stripes {i}" for i in range(400))
    await ingest(ingestion, other_user, "big.md", sections)
    small = "\n\n".join(f"# T{i}\n\nunrelated topic {i} about zebra care" for i in range(12))
    await ingest(ingestion, user_id, "small.md", small)
    await pool.execute("ANALYZE")
    result = await retrieval.search(user_id, "zebra stripes", mode="vector", top_k=20)
    assert len(result.chunks) == 12


async def test_document_filter(ingestion, retrieval, user_id):
    first = await ingest(ingestion, user_id, "a.md", "zebra one")
    await ingest(ingestion, user_id, "b.md", "zebra two")
    for mode in ("vector", "keyword", "hybrid"):
        result = await retrieval.search(user_id, "zebra", mode=mode, document_ids=[first["id"]])
        assert [c.filename for c in result.chunks] == ["a.md"]
        assert (await retrieval.search(user_id, "zebra", mode=mode, document_ids=[])).chunks == []


async def test_chunks_from_another_embedding_model_are_not_compared(
    ingestion, retrieval, pool, user_id
):
    await ingest(ingestion, user_id, "a.md", "zebra")
    await pool.execute("UPDATE chunks SET embedding_model = 'older-model'")
    assert await _found(retrieval, user_id, "zebra", "vector") == []
    assert await _found(retrieval, user_id, "zebra", "hybrid") == ["a.md"]


class BrokenEmbedder(HashEmbedder):
    async def embed_query(self, text):
        raise RuntimeError("model file missing at /secret/path")


async def test_embedding_failure_degrades(ingestion, pool, settings, user_id):
    await ingest(ingestion, user_id, "a.md", "zebra")
    broken = RetrievalService(pool, BrokenEmbedder(), settings)
    hybrid = await broken.search(user_id, "zebra")
    assert hybrid.degraded and "secret" not in hybrid.degraded_reason
    assert [(c.vector_rank, c.keyword_rank) for c in hybrid.chunks] == [(None, 1)]
    vector = await broken.search(user_id, "zebra", mode="vector")
    assert vector.degraded and vector.chunks == []
    assert not (await broken.search(user_id, "zebra", mode="keyword")).degraded
    compared = await broken.compare(user_id, "zebra")
    assert [compared[m].degraded for m in ("vector", "keyword", "hybrid")] == [True, False, True]


async def test_compare_matches_separate_searches(ingestion, retrieval, user_id):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    compared = await retrieval.compare(user_id, "check ERR-4012", top_k=2)
    for mode, result in compared.items():
        alone = await retrieval.search(user_id, "check ERR-4012", mode=mode, top_k=2)
        assert result.model_dump(exclude={"latency_ms"}) == alone.model_dump(exclude={"latency_ms"})


async def test_section_window(ingestion, retrieval, pool, user_id):
    row = await ingest(ingestion, user_id, "a.md", "\n\n".join(f"# H{i}\n\nt{i}" for i in range(5)))
    ids = [r["id"] for r in await pool.fetch("SELECT id FROM chunks ORDER BY position")]
    section = await retrieval.get_section(user_id, row["id"], ids[0], window=1)
    assert [c.heading for c in section] == ["H0", "H1"]
    section = await retrieval.get_section(user_id, row["id"], ids[2], window=1)
    assert [c.heading for c in section] == ["H1", "H2", "H3"]


def test_query_parsing():
    parsed = parse_query("Is the 30-day on-call limit in v2.3.1, HR-204 or error 4012 and/or 1.3?")
    assert parsed.identifiers == ["v2.3.1", "hr-204", "and/or"]
    assert {"30", "day", "on", "call", "4012", "1.3"} <= set(parsed.words)
    assert parsed.exact_words == ["-4012"]


@pytest.mark.parametrize(
    "query", ["error \u00b3\u00b3\u00b3", "error \u2460/\u2460", "\u00b3\u00b3\u00b3"]
)
@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
async def test_digits_postgresql_does_not_recognise_are_ignored(
    ingestion, retrieval, user_id, query, mode
):
    await ingest(ingestion, user_id, "runbook.md", RUNBOOK)
    result = await retrieval.search(user_id, query, mode=mode)
    assert result.chunks or "error" not in query
