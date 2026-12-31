"""Upload, list and delete documents."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile
from pydantic import BaseModel

from app.api.deps import get_ingestion, get_pool
from app.auth import CurrentUser
from app.rag.extraction import UnsupportedFileError
from app.rag.ingestion import (
    DOCUMENT_COLUMNS,
    DocumentLimitError,
    FileTooLargeError,
    IngestionService,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])

Pool = Annotated[asyncpg.Pool, Depends(get_pool)]
Ingestion = Annotated[IngestionService, Depends(get_ingestion)]


class Document(BaseModel):
    id: UUID
    filename: str
    content_type: str
    byte_size: int
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None
    page_count: int | None
    chunk_count: int
    created_at: datetime


class DocumentList(BaseModel):
    documents: list[Document]


@router.post("", status_code=202, responses={200: {"description": "Already uploaded"}})
async def upload(
    file: UploadFile, response: Response, user: CurrentUser, ingestion: Ingestion
) -> Document:
    data = await file.read()
    try:
        row = await ingestion.submit(user.id, file.filename or "", file.content_type or "", data)
    except FileTooLargeError as exc:
        raise HTTPException(413, str(exc)) from None
    except UnsupportedFileError as exc:
        raise HTTPException(415, str(exc)) from None
    except DocumentLimitError as exc:
        raise _limit_error(exc) from None
    if row["duplicate"]:
        response.status_code = 200
    return Document(**row)


@router.post("/samples", status_code=202)
async def load_samples(user: CurrentUser, ingestion: Ingestion) -> DocumentList:
    try:
        rows = await ingestion.submit_samples(user.id)
    except DocumentLimitError as exc:
        raise _limit_error(exc) from None
    return DocumentList(documents=[Document(**row) for row in rows])


@router.get("")
async def list_documents(user: CurrentUser, pool: Pool) -> DocumentList:
    rows = await pool.fetch(
        f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE user_id = $1 "
        "ORDER BY created_at DESC, filename",
        user.id,
    )
    return DocumentList(documents=[Document(**row) for row in rows])


@router.get("/{document_id}")
async def get_document(document_id: UUID, user: CurrentUser, pool: Pool) -> Document:
    row = await pool.fetchrow(
        f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE id = $1 AND user_id = $2",
        document_id,
        user.id,
    )
    if row is None:
        raise HTTPException(404, "Document not found.")
    return Document(**row)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID, user: CurrentUser, pool: Pool) -> None:
    """Chunks go with it through ON DELETE CASCADE."""
    deleted = await pool.fetchval(
        "DELETE FROM documents WHERE id = $1 AND user_id = $2 RETURNING id", document_id, user.id
    )
    if deleted is None:
        raise HTTPException(404, "Document not found.")


def _limit_error(exc: DocumentLimitError) -> HTTPException:
    return HTTPException(409, {"type": "document_limit", "message": str(exc)})
