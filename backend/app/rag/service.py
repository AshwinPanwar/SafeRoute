"""Vector, keyword and hybrid search over one user's documents."""

import asyncio
import logging
import time
from collections.abc import Awaitable
from uuid import UUID

import asyncpg

from app.config import Settings
from app.db import to_vector
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.keywords import parse_query
from app.rag.types import Embedder, RetrievalMode, RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)

_MAX_QUERY_CHARS = 8000
_MAX_SECTION_WINDOW = 5
_DEGRADED_REASON = "The query could not be embedded, so vector search was unavailable."

_COLUMNS = """
    c.id AS chunk_id, c.document_id, d.filename, c.text, c.page, c.heading, c.char_start, c.char_end
"""

# An exact scan of the user's own chunks, not an HNSW search. HNSW walks the shared index first and
# filters by user afterwards, so with pgvector < 0.8 (no iterative scan) a user who owns a small
# share of the table can get far fewer than 20 rows, or none. Upload limits bound each user's set,
# so an exact scan is affordable and has perfect recall: about 25 ms for 5,000 chunks and 190 ms at
# the 50,000 maximum on a laptop. MATERIALIZED stops the planner from using the index after all.
_VECTOR_SQL = f"""
WITH scored AS MATERIALIZED (
    SELECT c.id, c.embedding <=> $2::vector AS distance
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE d.user_id = $1 AND c.embedding_model = $3
      AND ($4::uuid[] IS NULL OR d.id = ANY($4))
)
SELECT {_COLUMNS}, 1 - s.distance AS score
FROM scored s JOIN chunks c ON c.id = s.id JOIN documents d ON d.id = c.document_id
ORDER BY s.distance, d.filename, c.position, c.id
LIMIT $5
"""

# Terms are combined with OR: a question rarely shares every word with its answer, and ts_rank
# already prefers chunks that match more of the terms. ts_rank knows nothing about term rarity,
# though, so a chunk repeating common words could outrank the only one containing "ERR-4012". Each
# matched identifier therefore adds a whole point, which always outweighs ts_rank (below 1).
#
# Casting to text and back is safe: the text is PostgreSQL's own quoted output, never user input.
# The '/' variant covers "ERR-4012/ERR-4013", where the parser reads the second as a file path.
_KEYWORD_SQL = f"""
WITH words AS (
    SELECT plainto_tsquery('english', w) AS en, plainto_tsquery('simple', w) AS simple
    FROM unnest($2::text[]) AS w
), identifiers AS (
    SELECT phraseto_tsquery('simple', i) || phraseto_tsquery('simple', '/' || i) AS q
    FROM unnest($4::text[]) AS i
), query AS (
    SELECT
        (SELECT string_agg(en::text, ' | ')::tsquery FROM words WHERE numnode(en) > 0) AS en,
        (SELECT string_agg(q::text, ' | ')::tsquery FROM (
            SELECT simple AS q FROM words WHERE numnode(en) > 0
            UNION ALL SELECT plainto_tsquery('simple', e) FROM unnest($3::text[]) AS e
            UNION ALL SELECT q FROM identifiers
        ) AS parts WHERE numnode(q) > 0) AS simple
), matched AS MATERIALIZED (
    SELECT c.id, d.filename, c.position,
        (SELECT count(*) FROM identifiers WHERE c.search_vector_simple @@ identifiers.q)
        + GREATEST(
            ts_rank(c.search_vector_en, query.en, 1),
            ts_rank(c.search_vector_simple, query.simple, 1)
        ) AS score
    FROM query, chunks c JOIN documents d ON d.id = c.document_id
    WHERE d.user_id = $1
      AND ($5::uuid[] IS NULL OR d.id = ANY($5))
      AND (c.search_vector_en @@ query.en OR c.search_vector_simple @@ query.simple)
    ORDER BY score DESC, d.filename, c.position, c.id
    LIMIT $6
)
SELECT {_COLUMNS}, m.score
FROM matched m JOIN chunks c ON c.id = m.id JOIN documents d ON d.id = c.document_id
ORDER BY m.score DESC, d.filename, c.position, c.id
"""


class RetrievalService:
    """Implements `Retriever`."""

    def __init__(self, pool: asyncpg.Pool, embedder: Embedder, settings: Settings) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings

    async def search(
        self,
        user_id: UUID,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        document_ids: list[UUID] | None = None,
    ) -> RetrievalResult:
        started = time.monotonic()
        top_k = top_k or self._settings.retrieval_top_k
        vector: list[RetrievedChunk] | None = None
        keyword: list[RetrievedChunk] = []
        if mode == "vector":
            vector = await self._vector(user_id, query, top_k, document_ids)
        elif mode == "keyword":
            keyword = await self._keyword(user_id, query, top_k, document_ids)
        else:
            vector, keyword = await asyncio.gather(
                self._vector(user_id, query, top_k, document_ids),
                self._keyword(user_id, query, top_k, document_ids),
            )
        return self._result(mode, vector, keyword, top_k, _ms_since(started))

    async def compare(
        self,
        user_id: UUID,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: list[UUID] | None = None,
    ) -> dict[RetrievalMode, RetrievalResult]:
        """All three modes, running each underlying search once."""
        started = time.monotonic()
        top_k = top_k or self._settings.retrieval_top_k

        async def timed[T](search: Awaitable[T]) -> tuple[T, int]:
            return await search, _ms_since(started)

        (vector, vector_ms), (keyword, keyword_ms) = await asyncio.gather(
            timed(self._vector(user_id, query, top_k, document_ids)),
            timed(self._keyword(user_id, query, top_k, document_ids)),
        )
        latency = {
            "vector": vector_ms,
            "keyword": keyword_ms,
            "hybrid": max(vector_ms, keyword_ms),  # the two searches run at the same time
        }
        return {m: self._result(m, vector, keyword, top_k, ms) for m, ms in latency.items()}

    async def get_section(
        self, user_id: UUID, document_id: UUID, chunk_id: UUID, *, window: int = 1
    ) -> list[RetrievedChunk]:
        window = max(0, min(window, _MAX_SECTION_WINDOW))
        rows = await self._pool.fetch(
            f"""
            SELECT {_COLUMNS}, 0::float AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            JOIN chunks target ON target.document_id = c.document_id AND target.id = $3
            WHERE d.user_id = $1 AND d.id = $2
              AND c.position BETWEEN target.position - $4 AND target.position + $4
            ORDER BY c.position
            """,
            user_id, document_id, chunk_id, window,
        )  # fmt: skip
        return [RetrievedChunk(**row) for row in rows]

    async def _vector(
        self, user_id: UUID, query: str, top_k: int, document_ids: list[UUID] | None
    ) -> list[RetrievedChunk] | None:
        """None means that the query could not be embedded."""
        query = _clean(query)
        if not query:
            return []
        try:
            embedding = await self._embedder.embed_query(query)
        except Exception:  # any backend failure degrades the search instead of failing it
            logger.exception("Query embedding failed; falling back to keyword search")
            return None
        rows = await self._pool.fetch(
            _VECTOR_SQL,
            user_id, to_vector(embedding), self._embedder.model_id, document_ids,
            self._candidates(top_k),
        )  # fmt: skip
        return [RetrievedChunk(**row) for row in rows]

    async def _keyword(
        self, user_id: UUID, query: str, top_k: int, document_ids: list[UUID] | None
    ) -> list[RetrievedChunk]:
        parsed = parse_query(_clean(query))
        rows = await self._pool.fetch(
            _KEYWORD_SQL,
            user_id, parsed.words, parsed.exact_words, parsed.identifiers, document_ids,
            self._candidates(top_k),
        )  # fmt: skip
        return [RetrievedChunk(**row) for row in rows]

    def _candidates(self, top_k: int) -> int:
        return max(top_k, self._settings.retrieval_candidates)

    def _result(
        self,
        mode: RetrievalMode,
        vector: list[RetrievedChunk] | None,
        keyword: list[RetrievedChunk],
        top_k: int,
        latency_ms: int,
    ) -> RetrievalResult:
        degraded = mode != "keyword" and vector is None
        by_mode = {"vector": [vector or []], "keyword": [keyword]}
        rankings = by_mode.get(mode, [vector or [], keyword])
        chunks = {chunk.chunk_id: chunk for ranking in rankings for chunk in ranking}
        if mode == "hybrid":
            fused = reciprocal_rank_fusion(
                [list(_ranks(r)) for r in rankings], self._settings.rrf_k
            )
        else:
            fused = [(chunk.chunk_id, chunk.score) for chunk in rankings[0]]
        vector_ranks = _ranks(vector or []) if mode != "keyword" else {}
        keyword_ranks = _ranks(keyword) if mode != "vector" else {}
        return RetrievalResult(
            mode=mode,
            chunks=[
                chunks[chunk_id].model_copy(
                    update={
                        "score": score,
                        "vector_rank": vector_ranks.get(chunk_id),
                        "keyword_rank": keyword_ranks.get(chunk_id),
                    }
                )
                for chunk_id, score in fused[:top_k]
            ],
            degraded=degraded,
            degraded_reason=_DEGRADED_REASON if degraded else None,
            latency_ms=latency_ms,
        )


def _ranks(chunks: list[RetrievedChunk]) -> dict[UUID, int]:
    return {chunk.chunk_id: rank for rank, chunk in enumerate(chunks, start=1)}


def _clean(query: str) -> str:
    """Remove what PostgreSQL cannot store as text, and bound the work a query can cause."""
    query = query[:_MAX_QUERY_CHARS].replace("\x00", " ")
    return query.encode("utf-8", "ignore").decode().strip()


def _ms_since(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
