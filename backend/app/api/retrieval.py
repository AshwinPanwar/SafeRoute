"""Vector, keyword and hybrid results side by side, for the Retrieval Inspector."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.api.deps import get_retriever
from app.auth import CurrentUser
from app.rag.service import RetrievalService
from app.rag.types import RetrievalResult

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[UUID] | None = Field(default=None, max_length=100)

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a search query.")
        return value


class CompareResponse(BaseModel):
    query: str
    vector: RetrievalResult
    keyword: RetrievalResult
    hybrid: RetrievalResult


@router.post("/compare")
async def compare(
    body: CompareRequest,
    user: CurrentUser,
    retriever: Annotated[RetrievalService, Depends(get_retriever)],
) -> CompareResponse:
    results = await retriever.compare(
        user.id, body.query, top_k=body.top_k, document_ids=body.document_ids
    )
    return CompareResponse(query=body.query, **results)
