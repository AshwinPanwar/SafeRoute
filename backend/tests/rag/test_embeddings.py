import json

import httpx
import pytest

from app.config import Settings
from app.rag.embeddings import (
    EmbeddingError,
    FastEmbedEmbedder,
    HashEmbedder,
    OpenAIEmbedder,
    build_embedder,
)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_real_model_ranks_by_meaning():
    embedder = FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
    query = await embedder.embed_query("How do I reset my password?")
    close, far = await embedder.embed_documents(
        ["Steps to recover access to your account", "The warehouse opens at nine"]
    )
    assert len(query) == 384
    assert cosine(query, query) == pytest.approx(1, abs=1e-4)
    assert cosine(query, close) > cosine(query, far) + 0.1


async def test_only_queries_get_the_bge_prefix(monkeypatch):
    embedder = FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
    seen = []
    monkeypatch.setattr(embedder, "_embed", lambda texts: seen.append(texts) or [[0.0]])
    await embedder.embed_query("q")
    await embedder.embed_documents(["d"])
    assert seen == [["Represent this sentence for searching relevant passages: q"], ["d"]]


async def test_hash_embedder_is_deterministic_and_normalised():
    first = await HashEmbedder().embed_query("Alpha beta")
    assert first == await HashEmbedder().embed_query("alpha, BETA")
    assert cosine(first, first) == pytest.approx(1)
    assert cosine(*await HashEmbedder().embed_documents(["", ""])) == pytest.approx(1)


async def openai(handler):
    return OpenAIEmbedder("key", "text-embedding-3-small", transport=httpx.MockTransport(handler))


async def test_openai_request_and_order():
    def handler(request):
        body = json.loads(request.content)
        assert body["dimensions"] == 384 and request.headers["authorization"] == "Bearer key"
        data = [{"index": i, "embedding": [float(i)] * 384} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data[::-1]})

    vectors = await (await openai(handler)).embed_documents(["a", "b"])
    assert [v[0] for v in vectors] == [0.0, 1.0]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(500, text="secret"), "HTTP 500"),
        (httpx.Response(200, json={"oops": 1}), "unexpected"),
        (httpx.Response(200, json={"data": []}), "Expected 1"),
        (httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}), "1 dimensions"),
    ],
)
async def test_openai_failures(response, message):
    with pytest.raises(EmbeddingError, match=message) as error:
        await (await openai(lambda _: response)).embed_documents(["a"])
    assert "secret" not in str(error.value)


def test_build_embedder():
    def settings(**values):
        return Settings(_env_file=None, **values)

    assert build_embedder(settings()).model_id == "BAAI/bge-small-en-v1.5"
    assert build_embedder(settings(embedding_backend="hash")).model_id == "hash-384"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_embedder(settings(embedding_backend="openai", openai_api_key=None))
    with pytest.raises(ValueError, match="text-embedding-3"):
        build_embedder(settings(embedding_backend="openai", openai_api_key="k"))
