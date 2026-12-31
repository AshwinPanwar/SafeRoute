"""Embedding backends.

Stored vectors are only comparable with queries embedded by the same model, so every backend has a
`model_id` that is saved with each chunk and there is no failover between backends.
"""

import asyncio
import hashlib
import math
import os
import re
import threading
from copy import copy
from pathlib import Path
from typing import Any

import httpx

from app.config import EMBEDDING_DIMENSIONS, Settings
from app.rag.types import Embedder

# BGE v1.5 English models were trained with this prefix on the query side only.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_DEFAULT_CACHE = Path(__file__).resolve().parents[3] / ".fastembed_cache"
_BATCH_SIZE = 16


class EmbeddingError(RuntimeError):
    """The embedding backend failed or returned something unusable."""


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    if settings.embedding_backend == "openai":
        if settings.openai_api_key is None:
            raise ValueError("EMBEDDING_BACKEND=openai needs OPENAI_API_KEY.")
        if not settings.embedding_model.startswith("text-embedding-3"):
            raise ValueError("EMBEDDING_BACKEND=openai needs a text-embedding-3 EMBEDDING_MODEL.")
        return OpenAIEmbedder(settings.openai_api_key.get_secret_value(), settings.embedding_model)
    return FastEmbedEmbedder(settings.embedding_model)


class FastEmbedEmbedder:
    """Runs an ONNX model locally. It loads on first use, in a worker thread."""

    # The model reads 512 WordPiece tokens, two of which are [CLS] and [SEP], and ignores the rest.
    max_input_tokens = 510

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_id = model_name
        self._cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or str(_DEFAULT_CACHE)
        self._query_prefix = _BGE_QUERY_PREFIX if re.search(r"bge-.*-en", model_name) else ""
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._embed, [self._query_prefix + text]))[0]

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Token counts from the model's own tokenizer. Blocking: call it from a worker thread."""
        self._load()
        return [
            len(encoding.ids)
            for encoding in self._tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = [vector.tolist() for vector in model.embed(texts, batch_size=_BATCH_SIZE)]
        return _checked(vectors, len(texts))

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding  # slow import, not needed by other backends

                try:
                    # Start without network access when the model is already cached.
                    model = TextEmbedding(
                        self.model_id, cache_dir=self._cache_dir, local_files_only=True
                    )
                except Exception:
                    model = TextEmbedding(self.model_id, cache_dir=self._cache_dir)
                # A copy, because truncation has to stay on for the tokenizer the model uses.
                tokenizer = copy(model.model.tokenizer)
                tokenizer.no_truncation()
                tokenizer.no_padding()
                self._tokenizer = tokenizer
                self._model = model
            return self._model


class OpenAIEmbedder:
    """`text-embedding-3-*`, shortened to the dimension of the database column."""

    max_input_tokens = 8000

    def __init__(
        self, api_key: str, model: str, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.model_id = f"openai/{model}"
        self._model = model
        self._client = httpx.AsyncClient(
            base_url="https://api.openai.com/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20.0,
            transport=transport,
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self._model, "input": texts, "dimensions": EMBEDDING_DIMENSIONS}
        try:
            response = await self._client.post("/embeddings", json=body)
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
        except httpx.HTTPStatusError as exc:
            raise EmbeddingError(f"OpenAI returned HTTP {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"OpenAI request failed ({type(exc).__name__}).") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError("OpenAI returned an unexpected response.") from exc
        return _checked(vectors, len(texts))

    async def embed_query(self, text: str) -> list[float]:
        # About four characters per token: a longer query would be rejected, not truncated.
        return (await self.embed_documents([text[: self.max_input_tokens * 2]]))[0]

    async def aclose(self) -> None:
        await self._client.aclose()


class HashEmbedder:
    """Deterministic hashed bag of words. For tests only: it has no notion of meaning."""

    model_id = "hash-384"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIMENSIONS
        for word in re.findall(r"\w+", text.lower()) or [""]:
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            sign = 1.0 if digest[7] & 1 else -1.0
            vector[int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS] += sign
        norm = math.hypot(*vector)
        if norm == 0:  # opposite signs cancelled out
            vector[0] = norm = 1.0
        return [value / norm for value in vector]


def _checked(vectors: list[list[float]], expected: int) -> list[list[float]]:
    if len(vectors) != expected:
        raise EmbeddingError(f"Expected {expected} embeddings but received {len(vectors)}.")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise EmbeddingError(
                f"The model returns {len(vector)} dimensions; the database stores "
                f"{EMBEDDING_DIMENSIONS}."
            )
        if not all(math.isfinite(value) for value in vector):
            raise EmbeddingError("The model returned a value that is not finite.")
    return vectors
