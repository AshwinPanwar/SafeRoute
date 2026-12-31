"""Replays provider streams through adapters over httpx.MockTransport. No network is used."""

import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx

from app.gateway.providers.anthropic import AnthropicAdapter
from app.gateway.providers.gemini import GeminiAdapter
from app.gateway.providers.openai import OpenAIAdapter
from app.gateway.providers.openrouter import OpenRouterAdapter
from app.gateway.types import CallContext, ChatMessage, ChatRequest, ProviderChunk, ToolCall

FIXTURES = Path(__file__).parent / "fixtures"
SECRET = "test-key-0123456789"
TIMEOUT = httpx.Timeout(5.0)
MODELS = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-3.5-flash-lite",
    "local": "llama-test",
    "openrouter": "openai/gpt-6-luna",
}


def fixture(name: str) -> bytes:
    return (FIXTURES / f"{name}.sse").read_bytes()


class ByteStream(httpx.AsyncByteStream):
    """Delivers `data` in `size`-byte pieces, optionally failing instead of ending cleanly."""

    def __init__(self, data: bytes, size: int = 7, error: Exception | None = None) -> None:
        self.data, self.size, self.error = data, size, error
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self.data), self.size):
            yield self.data[start : start + self.size]
        if self.error:
            raise self.error

    async def aclose(self) -> None:
        self.closed = True


class Upstream:
    """A fake provider that records the requests it receives."""

    def __init__(
        self,
        data: bytes = b"",
        *,
        size: int = 7,
        status: int = 200,
        headers: dict[str, str] | None = None,
        error: Exception | None = None,
        connect_error: Exception | None = None,
    ) -> None:
        self.stream = ByteStream(data, size, error)
        self.status, self.headers, self.connect_error = status, headers or {}, connect_error
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.connect_error:
            raise self.connect_error
        return httpx.Response(self.status, headers=self.headers, stream=self.stream)

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[0].content)


def make_adapter(provider: str, upstream: Upstream, model: str | None = None):
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    model = model or MODELS[provider]
    if provider == "local":
        return OpenAIAdapter(
            client,
            name="local",
            base_url="http://localhost:11434/v1/",
            model=model,
            api_key=None,
            timeout=TIMEOUT,
        )
    cls = {"openai": OpenAIAdapter, "anthropic": AnthropicAdapter, "gemini": GeminiAdapter}
    cls["openrouter"] = OpenRouterAdapter
    return cls[provider](client, model=model, api_key=SECRET, timeout=TIMEOUT)


def ask(text: str = "Hi", **kwargs: Any) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=text)], **kwargs)


async def collect(adapter, request: ChatRequest | None = None) -> list[ProviderChunk]:
    async with aclosing(adapter.stream(request or ask(), CallContext())) as stream:
        return [chunk async for chunk in stream]


async def sent_body(
    provider: str, request: ChatRequest, model: str | None = None
) -> dict[str, Any]:
    """The JSON an adapter sends for `request`."""
    upstream = Upstream(fixture(f"{'openai' if provider == 'local' else provider}_text"))
    await collect(make_adapter(provider, upstream, model), request)
    return upstream.body


def text_of(chunks: list[ProviderChunk]) -> str:
    return "".join(c.text for c in chunks)


def finish_of(chunks: list[ProviderChunk]) -> list[str]:
    return [c.finish_reason for c in chunks if c.finish_reason]


def usage_of(chunks: list[ProviderChunk]) -> tuple[int, int]:
    last = [c.usage for c in chunks if c.usage][-1]
    return last.tokens_in, last.tokens_out


def calls_of(chunks: list[ProviderChunk]) -> list[ToolCall]:
    """Assembles tool-call fragments the way the gateway does."""
    calls: dict[int, ToolCall] = {}
    for delta in (d for c in chunks for d in c.tool_calls):
        call = calls.setdefault(delta.index, ToolCall(id=delta.id or "", name="", arguments=""))
        call.name += delta.name or ""
        call.arguments += delta.arguments
        call.provider_data.update(delta.provider_data)
    return [calls[i] for i in sorted(calls)]


def tool_history(calls: list[ToolCall], *, text: str | None = None) -> list[ChatMessage]:
    """A conversation in which `calls` were made in parallel and all were answered."""
    results = [
        ChatMessage(role="tool", tool_call_id=c.id, content=f'{{"n": {i}}}')
        for i, c in enumerate(calls)
    ]
    return [
        ChatMessage(role="system", content="Be brief."),
        ChatMessage(role="user", content="Look it up"),
        ChatMessage(role="assistant", content=text, tool_calls=calls),
        *results,
    ]
