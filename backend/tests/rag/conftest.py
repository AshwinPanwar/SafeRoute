import pytest

from app.rag.embeddings import HashEmbedder
from app.rag.ingestion import IngestionService
from app.rag.service import RetrievalService


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def ingestion(pool, embedder, settings):
    return IngestionService(pool, embedder, settings)


@pytest.fixture
def retrieval(pool, embedder, settings):
    return RetrievalService(pool, embedder, settings)


@pytest.fixture
async def other_user(pool):
    return await pool.fetchval("INSERT INTO users (is_guest) VALUES (true) RETURNING id")
