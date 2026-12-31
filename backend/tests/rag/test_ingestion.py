import asyncio
import threading

import pytest

from app.rag.embeddings import EmbeddingError, HashEmbedder
from app.rag.extraction import UnsupportedFileError
from app.rag.ingestion import DocumentLimitError, FileTooLargeError, IngestionService
from tests.rag.helpers import encrypt_pdf, ingest, make_pdf


async def document(pool, document_id):
    return await pool.fetchrow("SELECT * FROM documents WHERE id = $1", document_id)


async def wait_for_status(pool, document_id, status):
    async with asyncio.timeout(10):
        while (await document(pool, document_id))["status"] != status:  # noqa: ASYNC110
            await asyncio.sleep(0.005)


async def test_markdown_becomes_ready(ingestion, pool, user_id):
    row = await ingest(ingestion, user_id, "../a.md", "# T\n\nHello there.")
    assert row["status"] == "queued" and row["filename"] == "a.md"
    stored = await document(pool, row["id"])
    assert (stored["status"], stored["chunk_count"], stored["source"]) == ("ready", 1, None)
    assert stored["page_count"] is None and stored["content_type"] == "text/markdown"
    chunk = await pool.fetchrow("SELECT * FROM chunks")
    assert chunk["heading"] == "T" and chunk["embedding_model"] == "hash-384"


async def test_pdf_pages_reach_the_chunks(ingestion, pool, user_id):
    lines = [
        f"{p} line {i} has several plain words in it" for p in ("one", "two") for i in range(60)
    ]
    row = await ingest(
        ingestion, user_id, "a.pdf", make_pdf(["\n".join(lines[:60]), "\n".join(lines[60:])])
    )
    assert (await document(pool, row["id"]))["page_count"] == 2
    chunks = await pool.fetch("SELECT text, page FROM chunks ORDER BY position")
    assert chunks[0]["text"].startswith("one line 0") and chunks[0]["page"] == 1
    assert chunks[-1]["text"].endswith("in it") and chunks[-1]["page"] == 2


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (make_pdf([""]), "no text layer"),
        (encrypt_pdf(make_pdf(["x"]), "pw"), "password protected"),
        (b"%PDF-1.7 broken", "corrupt"),
    ],
)
async def test_unreadable_pdfs_fail_with_a_reason(ingestion, pool, user_id, data, message):
    row = await ingest(ingestion, user_id, "a.pdf", data)
    stored = await document(pool, row["id"])
    assert stored["status"] == "failed" and message in stored["error"]
    assert stored["source"] is None


async def test_rejected_before_queueing(ingestion, pool, settings, user_id):
    with pytest.raises(UnsupportedFileError):
        await ingestion.submit(user_id, "a.png", "image/png", b"\x89PNG\x00")
    with pytest.raises(UnsupportedFileError, match="empty"):
        await ingestion.submit(user_id, "a.md", "text/markdown", b"")
    with pytest.raises(FileTooLargeError, match="10 MB"):
        await ingestion.submit(user_id, "a.md", "", b"x" * (settings.max_upload_bytes + 1))
    assert await pool.fetchval("SELECT count(*) FROM documents") == 0


async def test_duplicates_return_the_first_document(ingestion, pool, user_id, other_user):
    first = await ingest(ingestion, user_id, "a.md", "same")
    again = await ingestion.submit(user_id, "renamed.md", "", b"same")
    assert again["id"] == first["id"] and again["duplicate"] and again["filename"] == "a.md"
    theirs = await ingestion.submit(other_user, "a.md", "", b"same")
    assert theirs["id"] != first["id"] and not theirs["duplicate"]


async def test_parallel_duplicates_create_one_document(ingestion, pool, user_id):
    rows = await asyncio.gather(*(ingestion.submit(user_id, "a.md", "", b"x") for _ in range(8)))
    assert len({r["id"] for r in rows}) == 1
    assert sum(not r["duplicate"] for r in rows) == 1


async def test_document_limit_holds_under_parallel_uploads(pool, embedder, settings, user_id):
    settings.max_documents_per_user = 3
    service = IngestionService(pool, embedder, settings)
    results = await asyncio.gather(
        *(service.submit(user_id, "a.md", "", f"doc {i}".encode()) for i in range(8)),
        return_exceptions=True,
    )
    assert sum(isinstance(r, DocumentLimitError) for r in results) == 5
    assert await pool.fetchval("SELECT count(*) FROM documents") == 3


class FlakyEmbedder(HashEmbedder):
    error: Exception | None = EmbeddingError("OpenAI returned HTTP 500.")

    async def embed_documents(self, texts):
        if self.error:
            raise self.error
        return await super().embed_documents(texts)


async def test_embedding_failure_then_retry(pool, settings, user_id):
    embedder = FlakyEmbedder()
    service = IngestionService(pool, embedder, settings)
    row = await ingest(service, user_id, "a.md", "text")
    stored = await document(pool, row["id"])
    assert stored["status"] == "failed" and "HTTP 500" in stored["error"]

    embedder.error = RuntimeError("path /secret/model")
    await ingest(service, user_id, "a.md", "text")
    stored = await document(pool, row["id"])
    assert "unavailable" in stored["error"] and "secret" not in stored["error"]

    embedder.error = None
    retry = await ingest(service, user_id, "a.md", "text")
    assert retry["id"] == row["id"] and not retry["duplicate"]
    stored = await document(pool, row["id"])
    assert (stored["status"], stored["error"], stored["chunk_count"]) == ("ready", None, 1)


async def test_worker_processes_uploads_in_the_background(ingestion, pool, user_id):
    await ingestion.start()
    try:
        for i in range(3):
            row = await ingestion.submit(user_id, "a.md", "", f"doc {i}".encode())
            await wait_for_status(pool, row["id"], "ready")
    finally:
        await ingestion.stop()


class BlockingEmbedder(HashEmbedder):
    """Holds a document in `processing` until released."""

    def __init__(self):
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def embed_documents(self, texts):
        self.reached.set()
        await self.release.wait()
        return await super().embed_documents(texts)


async def test_interrupted_document_is_finished_after_a_restart(ingestion, pool, settings, user_id):
    blocking = BlockingEmbedder()
    first = IngestionService(pool, blocking, settings)
    await first.start()
    row = await first.submit(user_id, "a.md", "", b"text")
    await blocking.reached.wait()
    await first.stop()
    stored = await document(pool, row["id"])
    assert (stored["status"], stored["chunk_count"]) == ("processing", 0)
    assert stored["attempts"] == 0  # an orderly stop is not held against it

    await ingestion.start()
    try:
        await wait_for_status(pool, row["id"], "ready")
    finally:
        await ingestion.stop()
    assert await pool.fetchval("SELECT count(*) FROM chunks") == 1


async def test_a_document_that_keeps_ending_the_process_is_given_up_on(ingestion, pool, user_id):
    fatal = await ingestion.submit(user_id, "fatal.md", "", b"text")

    async def die(*args):
        raise asyncio.CancelledError  # stops the worker with no chance to record a result

    save, ingestion._save = ingestion._save, die
    for attempt in (1, 2, 3):
        await ingestion._recover()
        with pytest.raises(asyncio.CancelledError):
            await ingestion._process_next()
        stored = await document(pool, fatal["id"])
        assert (stored["status"], stored["attempts"]) == ("processing", attempt)
    await ingestion._recover()
    stored = await document(pool, fatal["id"])
    assert (stored["status"], stored["source"]) == ("failed", None)
    assert "interrupted too often" in stored["error"]

    ingestion._save = save
    await ingest(ingestion, user_id, "fatal.md", "text")  # uploading again starts afresh
    stored = await document(pool, fatal["id"])
    assert (stored["status"], stored["attempts"]) == ("ready", 1)


async def test_a_large_batch_does_not_hold_up_other_users(pool, settings, user_id, other_user):
    order = []

    class Recording(HashEmbedder):
        async def embed_documents(self, texts):
            order.extend(texts)
            return await super().embed_documents(texts)

    service = IngestionService(pool, Recording(), settings)
    for i in range(4):
        await service.submit(user_id, "a.md", "", f"batch {i}".encode())
    await service._process_next()
    for i in range(2):
        await service.submit(other_user, "b.md", "", f"other {i}".encode())
    while await service._process_next():
        pass
    assert order == ["batch 0", "other 0", "batch 1", "other 1", "batch 2", "batch 3"]


async def test_document_deleted_while_processing(pool, settings, user_id):
    blocking = BlockingEmbedder()
    service = IngestionService(pool, blocking, settings)
    await service.start()
    try:
        row = await service.submit(user_id, "a.md", "", b"text")
        await blocking.reached.wait()
        await pool.execute("DELETE FROM documents WHERE id = $1", row["id"])
        blocking.release.set()
        following = await service.submit(user_id, "b.md", "", b"other")
        await wait_for_status(pool, following["id"], "ready")
    finally:
        await service.stop()
    assert await pool.fetchval("SELECT count(*) FROM chunks") == 1


async def test_two_workers_never_take_the_same_document(pool, embedder, settings, user_id):
    seen: list[str] = []

    class Recording(HashEmbedder):
        async def embed_documents(self, texts):
            seen.extend(texts)
            return await super().embed_documents(texts)

    services = [IngestionService(pool, Recording(), settings) for _ in range(4)]
    for i in range(12):
        await services[0].submit(user_id, "a.md", "", f"doc {i}".encode())

    async def drain(service):
        while await service._process_next():
            pass

    await asyncio.gather(*(drain(s) for s in services))
    assert sorted(seen) == sorted(f"doc {i}" for i in range(12))


async def test_failed_save_leaves_no_partial_chunks(pool, settings, user_id):
    class WrongSize(HashEmbedder):
        async def embed_documents(self, texts):
            return [*(await super().embed_documents(texts))[:-1], [1.0, 2.0]]

    service = IngestionService(pool, WrongSize(), settings)
    row = await ingest(service, user_id, "a.md", "# A\n\none\n\n# B\n\ntwo")
    stored = await document(pool, row["id"])
    assert stored["status"] == "failed" and "unexpectedly" in stored["error"]
    assert await pool.fetchval("SELECT count(*) FROM chunks") == 0


async def test_lost_connection_is_not_blamed_on_the_document(ingestion, pool, user_id, monkeypatch):
    monkeypatch.setattr("app.rag.ingestion._ERROR_BACKOFF_S", 0)
    save, calls = ingestion._save, []

    async def flaky(*args):
        calls.append(args)
        if len(calls) == 1:
            raise ConnectionResetError
        await save(*args)

    monkeypatch.setattr(ingestion, "_save", flaky)
    row = await ingestion.submit(user_id, "a.md", "", b"text")
    await ingestion.start()
    try:
        await wait_for_status(pool, row["id"], "ready")
    finally:
        await ingestion.stop()
    assert len(calls) == 2


async def test_too_many_sections_fail(ingestion, pool, user_id):
    row = await ingest(ingestion, user_id, "a.md", "# h\n\nt\n\n" * 2001)
    assert "more than 2,000 sections" in (await document(pool, row["id"]))["error"]


async def test_reading_does_not_run_on_the_event_loop(pool, settings, user_id):
    threads = []

    class Tokenizing(HashEmbedder):
        def count_tokens(self, texts):
            threads.append(threading.current_thread())
            return [1] * len(texts)

    await ingest(IngestionService(pool, Tokenizing(), settings), user_id, "a.md", "text")
    assert threads and threading.main_thread() not in threads


async def test_samples_are_all_or_nothing(pool, embedder, settings, user_id):
    settings.max_documents_per_user = 2
    service = IngestionService(pool, embedder, settings)
    with pytest.raises(DocumentLimitError):
        await service.submit_samples(user_id)
    assert await pool.fetchval("SELECT count(*) FROM documents") == 0
