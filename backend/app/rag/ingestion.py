"""Accepts uploads and turns them into searchable chunks in the background.

The `documents` table is the queue: a job survives a restart because its source bytes are stored
until it finishes, and claiming with FOR UPDATE SKIP LOCKED never hands one job to two workers.
"""

import asyncio
import contextlib
import hashlib
import logging
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg

from app.config import Settings
from app.db import to_vector
from app.rag.chunking import Chunk, approximate_token_counts, chunk_document
from app.rag.embeddings import EmbeddingError
from app.rag.extraction import (
    PDF,
    DocumentError,
    ExtractedText,
    UnsupportedFileError,
    clean_filename,
    detect_type,
    extract,
)
from app.rag.pdf import extract_pdf
from app.rag.types import Embedder

logger = logging.getLogger(__name__)

SAMPLES = Path(__file__).parent / "samples"
DOCUMENT_COLUMNS = (
    "id, filename, content_type, byte_size, status, error, page_count, chunk_count, created_at"
)

_IDLE_POLL_S = 5.0
_ERROR_BACKOFF_S = 2.0
_EMBED_BATCH = 32
# A file of tiny headings would otherwise create over 100,000 chunks to embed. With the document
# limit this also bounds the exact vector scan in `service.py`.
_MAX_CHUNKS = 2000
_COMMIT_TIMEOUT_S = 300.0
# A document that was being processed when the server died may be the reason it did.
_MAX_ATTEMPTS = 3


class FileTooLargeError(ValueError):
    pass


class DocumentLimitError(ValueError):
    """The user already has as many documents as allowed."""


class IngestionService:
    def __init__(self, pool: asyncpg.Pool, embedder: Embedder, settings: Settings) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings
        # Embedders that run a local model also expose its tokenizer and input limit.
        self._count_tokens = getattr(embedder, "count_tokens", approximate_token_counts)
        self._chunk_tokens = min(
            settings.chunk_target_tokens,
            getattr(embedder, "max_input_tokens", settings.chunk_target_tokens),
        )
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._current: UUID | None = None  # the document being processed

    async def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._work(), name="ingestion-worker")

    async def stop(self) -> None:
        """A document that is being processed is picked up again by the next start."""
        interrupted = self._current
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        if interrupted is not None:  # an orderly stop says nothing against the document
            try:
                await self._pool.execute(
                    "UPDATE documents SET attempts = attempts - 1 "
                    "WHERE id = $1 AND status = 'processing'",
                    interrupted,
                )
            except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
                logger.warning("Could not release document %s", interrupted, exc_info=True)

    async def submit(
        self, user_id: UUID, filename: str, content_type: str, data: bytes
    ) -> dict[str, Any]:
        """Queue a document and return its row plus `duplicate`.

        `duplicate` is true when the user already has this content. A failed document is queued
        again instead. `content_type` is what the client claimed and is ignored: the stored type
        comes from the content.
        """
        return (await self._submit_all(user_id, [(filename, data)]))[0]

    async def submit_samples(self, user_id: UUID) -> list[dict[str, Any]]:
        """Queue every bundled sample document, or none of them if they do not all fit."""
        files = [(path.name, path.read_bytes()) for path in sorted(SAMPLES.glob("*.md"))]
        return await self._submit_all(user_id, files)

    async def _submit_all(
        self, user_id: UUID, files: list[tuple[str, bytes]]
    ) -> list[dict[str, Any]]:
        named = [(clean_filename(name), data) for name, data in files]
        checked = [(name, self._check(name, data), data) for name, data in named]
        async with self._pool.acquire() as conn, conn.transaction():
            # Locking the user row makes count-then-insert safe against parallel uploads. NO KEY
            # UPDATE does not block other tables from inserting rows that reference this user.
            await conn.execute("SELECT 1 FROM users WHERE id = $1 FOR NO KEY UPDATE", user_id)
            rows = [await self._enqueue(conn, user_id, *file) for file in checked]
        self._wake.set()
        return rows

    def _check(self, filename: str, data: bytes) -> str:
        if not data:
            raise UnsupportedFileError("The file is empty.")
        if len(data) > self._settings.max_upload_bytes:
            limit = self._settings.max_upload_bytes / 1024 / 1024
            raise FileTooLargeError(f"The file is too large. The limit is {limit:g} MB.")
        return detect_type(filename, data)

    async def _enqueue(
        self, conn: asyncpg.Connection, user_id: UUID, filename: str, content_type: str, data: bytes
    ) -> dict[str, Any]:
        digest = hashlib.sha256(data).hexdigest()
        existing = await conn.fetchrow(
            f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE user_id = $1 AND content_hash = $2",
            user_id,
            digest,
        )
        if existing is not None and existing["status"] != "failed":
            return {**existing, "duplicate": True}
        if existing is not None:
            row = await conn.fetchrow(
                "UPDATE documents SET status = 'queued', error = NULL, source = $2, filename = $3, "
                "content_type = $4, attempts = 0, updated_at = now() "
                f"WHERE id = $1 RETURNING {DOCUMENT_COLUMNS}",
                existing["id"], data, filename, content_type,
            )  # fmt: skip
            return {**row, "duplicate": False}
        limit = self._settings.max_documents_per_user
        count = await conn.fetchval("SELECT count(*) FROM documents WHERE user_id = $1", user_id)
        if count >= limit:
            raise DocumentLimitError(
                f"You can store up to {limit} documents. Delete one and try again."
            )
        row = await conn.fetchrow(
            "INSERT INTO documents "
            "(user_id, filename, content_type, byte_size, content_hash, source) "
            f"VALUES ($1, $2, $3, $4, $5, $6) RETURNING {DOCUMENT_COLUMNS}",
            user_id, filename, content_type, len(data), digest, data,
        )  # fmt: skip
        return {**row, "duplicate": False}

    # ---- Worker ----

    async def _work(self) -> None:
        while True:
            try:
                await self._recover()
                while True:
                    # Cleared before looking, so an upload that arrives meanwhile is not missed.
                    self._wake.clear()
                    if not await self._process_next():
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._wake.wait(), _IDLE_POLL_S)
            except Exception:  # typically the database being unreachable
                logger.exception("Ingestion worker error; retrying")
                await asyncio.sleep(_ERROR_BACKOFF_S)

    async def _recover(self) -> None:
        """Requeue documents left behind by a crash. Safe because there is one worker process.

        Even if two overlapped during a deploy, `_save` lets only the first result through.
        """
        await self._pool.execute(
            """
            UPDATE documents SET
                status = CASE WHEN attempts < $1 THEN 'queued' ELSE 'failed' END,
                error = CASE WHEN attempts < $1 THEN NULL ELSE $2 END,
                source = CASE WHEN attempts < $1 THEN source END,
                updated_at = now()
            WHERE status = 'processing'
            """,
            _MAX_ATTEMPTS,
            "Processing was interrupted too often. Upload the file again to retry.",
        )

    async def _process_next(self) -> bool:
        """Process one queued document. False when there is none.

        The user who has waited longest since their last document goes first, so a large batch
        from one user delays everyone else by at most one document each.
        """
        job = await self._pool.fetchrow(
            """
            UPDATE documents SET
                status = 'processing', attempts = attempts + 1, updated_at = clock_timestamp()
            WHERE id = (
                SELECT id FROM documents d WHERE status = 'queued'
                ORDER BY (
                    SELECT max(updated_at) FROM documents
                    WHERE user_id = d.user_id AND status <> 'queued'
                ) NULLS FIRST, created_at, id
                FOR UPDATE SKIP LOCKED LIMIT 1
            )
            RETURNING id, content_type, source
            """
        )
        if job is None:
            return False
        self._current = job["id"]
        try:
            if job["content_type"] == PDF:
                document = await extract_pdf(job["source"])
            else:
                document = await asyncio.to_thread(extract, job["content_type"], job["source"])
            chunks = await asyncio.to_thread(self._chunk, document, job["content_type"])
            embeddings = await self._embed([chunk.text for chunk in chunks])
            await self._save(job["id"], document.page_count, chunks, embeddings)
        except (DocumentError, UnsupportedFileError) as exc:
            await self._fail(job["id"], str(exc))
        except EmbeddingError as exc:
            logger.warning("Embedding failed for document %s: %s", job["id"], exc)
            await self._fail(job["id"], f"Embedding failed: {exc} Upload the file again to retry.")
        except (asyncpg.PostgresConnectionError, asyncpg.InterfaceError, ConnectionError):
            raise  # not the document's fault: `_work` reconnects and requeues it
        except Exception:
            logger.exception("Could not process document %s", job["id"])
            await self._fail(
                job["id"], "Processing failed unexpectedly. Upload the file again to retry."
            )
        return True

    def _chunk(self, document: ExtractedText, content_type: str) -> list[Chunk]:
        chunks = chunk_document(
            document,
            content_type,
            count_tokens=self._count_tokens,
            target_tokens=self._chunk_tokens,
            overlap_tokens=min(self._settings.chunk_overlap_tokens, self._chunk_tokens // 2),
        )
        if len(chunks) > _MAX_CHUNKS:
            raise DocumentError(f"The document splits into more than {_MAX_CHUNKS:,} sections.")
        return chunks

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        # Small batches, because a thread cannot be cancelled and would delay a shutdown.
        for i in range(0, len(texts), _EMBED_BATCH):
            try:
                vectors += await self._embedder.embed_documents(texts[i : i + _EMBED_BATCH])
            except EmbeddingError:
                raise
            except Exception as exc:
                logger.exception("Embedding backend error")
                raise EmbeddingError("the embedding model is unavailable.") from exc
        return vectors

    async def _save(
        self,
        document_id: UUID,
        page_count: int | None,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Chunks and the `ready` status become visible together, or not at all."""
        async with self._pool.acquire() as conn, conn.transaction():
            status = await conn.fetchval(
                "SELECT status FROM documents WHERE id = $1 FOR UPDATE", document_id
            )
            if status != "processing":
                logger.info("Document %s was deleted or finished elsewhere", document_id)
                return
            await conn.executemany(
                "INSERT INTO chunks (document_id, position, text, page, heading, char_start, "
                "char_end, token_count, embedding, embedding_model) "
                "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10)",
                [
                    (
                        document_id, position, c.text, c.page, c.heading, c.char_start, c.char_end,
                        c.token_count, to_vector(embedding), self._embedder.model_id,
                    )
                    for position, (c, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
                timeout=_COMMIT_TIMEOUT_S,
            )  # fmt: skip
            await conn.execute(
                "UPDATE documents SET status = 'ready', error = NULL, page_count = $2, "
                "chunk_count = $3, source = NULL, updated_at = now() WHERE id = $1",
                document_id, page_count, len(chunks),
            )  # fmt: skip

    async def _fail(self, document_id: UUID, message: str) -> None:
        # The source is not needed: retrying means uploading the file again.
        await self._pool.execute(
            "UPDATE documents SET status = 'failed', error = $2, source = NULL, updated_at = now() "
            "WHERE id = $1 AND status = 'processing'",
            document_id,
            message,
        )
