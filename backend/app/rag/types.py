"""Shared retrieval contracts used by the agent, the chat API and the evaluation script."""

from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, Field

RetrievalMode = Literal["vector", "keyword", "hybrid"]


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    text: str
    page: int | None = None
    heading: str | None = None
    char_start: int
    char_end: int
    score: float  # cosine similarity, keyword score (see rag/service.py) or RRF score
    vector_rank: int | None = None  # 1-based; None when that retriever did not return it
    keyword_rank: int | None = None


class RetrievalResult(BaseModel):
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    degraded: bool = False  # embedding failed, so hybrid fell back to keyword only
    degraded_reason: str | None = None
    latency_ms: int = 0


class Citation(BaseModel):
    label: int  # the number in "[1]"
    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int | None = None
    heading: str | None = None
    text: str
    char_start: int
    char_end: int


class CitedText(BaseModel):
    text: str  # invalid labels removed
    citations: list[Citation] = Field(default_factory=list)
    removed_labels: list[int] = Field(default_factory=list)


class Embedder(Protocol):
    model_id: str

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Retriever(Protocol):
    async def search(
        self,
        user_id: UUID,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        document_ids: list[UUID] | None = None,
    ) -> RetrievalResult: ...

    async def get_section(
        self, user_id: UUID, document_id: UUID, chunk_id: UUID, *, window: int = 1
    ) -> list[RetrievedChunk]:
        """The chunk and its neighbours, or an empty list if the user does not own it."""
        ...
