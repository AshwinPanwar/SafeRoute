"""Behaviour every adapter must share, checked against all of them."""

import asyncio
import json
import traceback
from contextlib import AsyncExitStack, aclosing
from datetime import UTC, datetime

import httpx
import pytest
from adapter_helpers import (
    SECRET,
    Upstream,
    ask,
    calls_of,
    collect,
    finish_of,
    fixture,
    make_adapter,
    sent_body,
    text_of,
    tool_history,
    usage_of,
)

from app.config import Settings
from app.gateway.providers._http import build_timeout, parse_retry_after
from app.gateway.types import (
    CallContext,
    ChatRequest,
    ErrorKind,
    ProviderError,
    ToolCall,
    ToolSpec,
)
from app.main import create_client

PROVIDERS = ["openai", "anthropic", "gemini"]


async def failure(provider: str, upstream: Upstream) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter(provider, upstream))
    return caught.value


# ---- Streams ----


@pytest.mark.parametrize("size", [1, 3, 64, 100_000])
@pytest.mark.parametrize(
    ("provider", "usage"), [("openai", (19, 10)), ("anthropic", (425, 15)), ("gemini", (8, 18))]
)
async def test_text_stream_at_any_chunk_size(provider, usage, size):
    chunks = await collect(make_adapter(provider, Upstream(fixture(f"{provider}_text"), size=size)))
    assert text_of(chunks) == "Héllo 世界 🚲"
    assert finish_of(chunks) == ["stop"]
    assert usage_of(chunks) == usage


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_parallel_tool_calls(provider):
    chunks = await collect(make_adapter(provider, Upstream(fixture(f"{provider}_tools"), size=5)))
    first, second = calls_of(chunks)
    assert (first.name, json.loads(first.arguments)) == ("search_documents", {"query": "ERR-4012"})
    assert (second.name, json.loads(second.arguments)) == ("get_time", {})
    assert first.id != second.id and first.id and second.id
    assert finish_of(chunks) == ["tool_calls"]


@pytest.mark.parametrize("name", ["text", "tools"])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_stream_cut_before_its_finish_reason_is_never_a_success(provider, name):
    data = fixture(f"{provider}_{name}")
    marker = {"openai": b'"finish_reason":"', "anthropic": b"stop_reason", "gemini": b'"finishR'}
    end = data.rindex(marker[provider])
    # Cut before that event and also in the middle of it.
    for cut in (data.rindex(b"\n\n", 0, end) + 2, end):
        error = await failure(provider, Upstream(data[:cut]))
        assert error.kind is ErrorKind.CONNECTION


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_drop_after_the_finish_reason_keeps_the_answer(provider):
    data = fixture(f"{provider}_text")
    marker = {"openai": b'"finish_reason":"', "anthropic": b'"end_turn"', "gemini": b'"finishR'}
    cut = data.index(b"\n\n", data.rindex(marker[provider])) + 2
    chunks = await collect(
        make_adapter(provider, Upstream(data[:cut], error=httpx.ReadError("reset")))
    )
    assert text_of(chunks) == "Héllo 世界 🚲"
    assert finish_of(chunks) == ["stop"]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("data", [b"data: {oops\n\n", b"data: [1]\n\n"])
async def test_malformed_events_are_provider_errors(provider, data):
    assert (await failure(provider, Upstream(data))).kind is ErrorKind.SERVER_ERROR


async def test_an_event_with_missing_fields_is_a_provider_error():
    data = b'data: {"type": "content_block_delta", "index": 0}\n\n'
    assert (await failure("anthropic", Upstream(data))).kind is ErrorKind.SERVER_ERROR


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_closing_the_iterator_closes_the_connection(provider):
    upstream = Upstream(fixture(f"{provider}_text"), size=20)
    async with aclosing(make_adapter(provider, upstream).stream(ask(), CallContext())) as stream:
        await anext(stream)
        assert not upstream.stream.closed
    assert upstream.stream.closed


async def test_text_that_cannot_be_encoded_is_a_bad_request():
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("openai", Upstream()), ask("\ud800"))
    assert caught.value.kind is ErrorKind.BAD_REQUEST


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_request_that_cannot_be_written_as_json_is_not_the_providers_fault(provider):
    upstream = Upstream()
    tool = ToolSpec(name="f", parameters={"maximum": float("inf")})
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter(provider, upstream), ask(tools=[tool]))
    assert caught.value.kind is ErrorKind.BAD_REQUEST
    assert upstream.requests == []


async def test_a_tool_result_that_only_looks_like_json_is_sent_as_text():
    call = ToolCall(id="c", name="f", arguments="{}")
    history = tool_history([call])
    history[-1].content = '{"a": 1e999}'
    body = await sent_body("gemini", ChatRequest(messages=history))
    result = body["contents"][-1]["parts"][0]["functionResponse"]["response"]
    assert result == {"result": '{"a": 1e999}'}


async def test_streams_do_not_wait_for_each_others_connections():
    """More streams than httpx's default limit of 100, all open at once."""

    async def serve(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        await writer.drain()
        await reader.read()  # until the client leaves
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    url = "http://{}:{}/".format(*server.sockets[0].getsockname())
    async with create_client() as client, AsyncExitStack() as streams:
        for _ in range(105):
            await streams.enter_async_context(
                client.stream("POST", url, timeout=httpx.Timeout(5, pool=0.2))
            )
    server.close()


# ---- Failures ----


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, ErrorKind.BAD_REQUEST),
        (401, ErrorKind.AUTH),
        (402, ErrorKind.RATE_LIMITED),
        (403, ErrorKind.AUTH),
        (404, ErrorKind.AUTH),
        (408, ErrorKind.SERVER_ERROR),
        (413, ErrorKind.CONTEXT_LENGTH),
        (422, ErrorKind.BAD_REQUEST),
        (429, ErrorKind.RATE_LIMITED),
        (500, ErrorKind.SERVER_ERROR),
        (503, ErrorKind.SERVER_ERROR),
        (529, ErrorKind.SERVER_ERROR),
    ],
)
async def test_status_mapping_without_a_usable_body(provider, status, kind):
    error = await failure(provider, Upstream(b"<html>proxy</html>", status=status))
    assert (error.kind, error.status) == (kind, status)


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_missing_model_is_explained(provider):
    upstream = Upstream(b'{"error": {"message": "nope"}}', status=404)
    error = await failure(provider, upstream)
    assert make_adapter(provider, upstream).model in error.message
    assert "not found" in error.message


@pytest.mark.parametrize("exception", [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_transport_failures(provider, exception):
    error = await failure(provider, Upstream(connect_error=exception(f"boom {SECRET}")))
    assert error.kind is ErrorKind.CONNECTION
    assert SECRET not in "".join(traceback.format_exception(error))


@pytest.mark.parametrize("status", [400, 401, 403, 429, 500])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_the_key_appears_only_in_a_header(provider, status):
    body = json.dumps({"error": {"message": f"Incorrect API key: {SECRET} or sk-ab12***wxyz"}})
    upstream = Upstream(body.encode(), status=status)
    error = await failure(provider, upstream)
    assert SECRET not in str(error) and "sk-ab12" not in str(error)
    request = upstream.requests[0]
    assert SECRET not in str(request.url) and SECRET.encode() not in request.content
    assert any(SECRET in value for value in request.headers.values())


async def test_long_upstream_messages_are_truncated():
    body = json.dumps({"error": {"message": "x" * 5000}}).encode()
    assert len((await failure("openai", Upstream(body, status=400))).message) < 400


# ---- Waiting ----


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_retry_after_reaches_the_error(provider):
    error = await failure(provider, Upstream(b"{}", status=429, headers={"Retry-After": "12"}))
    assert error.retry_after_s == 12


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({"retry-after-ms": "junk", "retry-after": "9"}, 9),
        ({"retry-after": "Thu, 31 Dec 2026 12:00:30 GMT"}, 30),
        ({"retry-after": "Thu, 31 Dec 2026 11:00:00 GMT"}, 0),
        ({"retry-after": "soon"}, None),
        ({"retry-after": "-5"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "inf"}, None),
        ({}, None),
    ],
)
def test_parse_retry_after(headers, expected):
    now = datetime(2026, 12, 31, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after(httpx.Headers(headers), now) == expected


def test_the_read_timeout_never_undercuts_a_watchdog():
    settings = Settings(
        _env_file=None,
        first_token_timeout_s=20,
        request_deadline_s=60,
        model_timeouts={"slow-model": {"first_token_s": 300}},
    )
    timeout = build_timeout(settings)
    assert timeout.read > 300
    assert timeout.connect is not None and timeout.connect <= 10
