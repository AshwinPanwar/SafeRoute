"""The chat, provider and metrics endpoints over HTTP, against PostgreSQL and the mock providers."""

import asyncio
import json
import math
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import httpx
import pytest
from adapter_helpers import Upstream, fixture, make_adapter
from fastapi import FastAPI
from gateway_fakes import HANG, ScriptedAdapter, answer, ask, end, error, text

from app.api import chat, metrics, providers
from app.auth import AuthUser, current_user
from app.errors import install_error_handlers
from app.gateway.providers.mock import FailureStore, MockAdapter
from app.gateway.service import GatewayService
from app.gateway.types import CallContext, ErrorKind, ProviderChunk, ToolCallDelta
from app.limits import llm_limit
from app.middleware import RequestContext
from app.rag.types import RetrievalResult, RetrievedChunk

URL = "/v1/chat/completions"
HELLO = {"model": "auto", "messages": [{"role": "user", "content": "Hello"}]}
EVENTS = {"X-SafeRoute-Events": "true"}


class FakeRetriever:
    def __init__(self, *texts: str) -> None:
        self.queries: list[tuple] = []
        self.result = RetrievalResult(
            mode="hybrid",
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    filename=f"doc{i}.md",
                    text=t,
                    char_start=0,
                    char_end=len(t),
                    score=1,
                )
                for i, t in enumerate(texts, 1)
            ],
            degraded=True,
            degraded_reason="embedding failed",
        )

    async def search(self, user_id, query, *, mode="hybrid", top_k=None, document_ids=None):
        self.queries.append((user_id, query, document_ids))
        return self.result


@asynccontextmanager
async def running(settings, pool, user_id, *adapters, retriever=None, **overrides):
    """A minimal app around the three routers, and a client signed in as `user_id`."""
    settings = settings.model_copy(update=overrides)
    failures = FailureStore()
    if not adapters:
        adapters = [
            MockAdapter(n, failures=failures, first_token_delay_s=0, token_delay_s=0)
            for n in ("mock-primary", "mock-backup")
        ]
    app = FastAPI()
    app.add_middleware(RequestContext)
    install_error_handlers(app)
    for module in (chat, metrics, providers):
        app.include_router(module.router)
    app.dependency_overrides[current_user] = lambda: AuthUser(user_id, None, True)
    app.dependency_overrides[llm_limit] = lambda: None
    app.state.settings, app.state.pool, app.state.failures = settings, pool, failures
    app.state.retriever = retriever or FakeRetriever()
    app.state.gateway = GatewayService(settings, list(adapters), pool)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        client.app = app
        yield client
    await app.state.gateway.aclose()


@pytest.fixture
def start(settings, pool, user_id):
    def _start(*adapters, **options):
        return running(settings, pool, user_id, *adapters, **options)

    return _start


def frames(body: str) -> list[tuple[str | None, object]]:
    """Strictly parse the SSE body into (event, data) pairs."""
    assert body.endswith("\n\n")
    parsed = []
    for block in body[:-2].split("\n\n"):
        event, data = None, None
        for line in block.split("\n"):
            name, _, value = line.partition(": ")
            if name == "event":
                event = value
            else:
                assert name == "data"
                data = value if value == "[DONE]" else json.loads(value)
        parsed.append((event, data))
    return parsed


def chunks_of(parsed) -> list[dict]:
    return [d for e, d in parsed if e is None and d != "[DONE]"]


def assert_openai_stream(parsed) -> str:
    """Check what the official SDKs rely on, and return the text."""
    assert parsed[-1] == (None, "[DONE]")
    chunks = chunks_of(parsed)
    assert len({(c["id"], c["created"], c["model"]) for c in chunks}) == 1
    assert all(c["object"] == "chat.completion.chunk" and c["model"] for c in chunks)
    choices = [c["choices"][0] for c in chunks if c["choices"]]
    assert choices[0]["delta"] == {"role": "assistant", "content": ""}
    assert [c["finish_reason"] for c in choices[:-1]] == [None] * (len(choices) - 1)
    assert choices[-1]["delta"] == {} and choices[-1]["finish_reason"]
    return "".join(c["delta"].get("content") or "" for c in choices)


# ---- Non-streaming ----


async def test_completion_format(start, pool, user_id):
    async with start() as client:
        response = await client.post(URL, json=HELLO)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "simulated-primary"
    [choice] = body["choices"]
    assert choice["message"]["role"] == "assistant"
    assert "simulated model" in choice["message"]["content"]
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0
    assert body["saferoute"]["provider"] == "mock-primary"
    assert body["saferoute"]["attempts"][0]["outcome"] == "succeeded"
    assert body["saferoute"]["citations"] == []
    request_id = UUID(response.headers["X-Request-ID"])
    row = await pool.fetchrow("SELECT * FROM llm_requests")
    assert (row["id"], row["user_id"], row["status"]) == (request_id, user_id, "succeeded")


async def test_failover_is_recorded_attempt_by_attempt(start, pool):
    async with start(inter_token_timeout_s=0.03) as client:
        await client.post("/api/providers/mock/failure", json={"mode": "stall_mid_stream"})
        body = (await client.post(URL, json=HELLO)).json()
    assert body["saferoute"]["provider"] == "mock-backup"
    rows = await pool.fetch("SELECT * FROM provider_attempts ORDER BY position")
    assert [(r["provider"], r["outcome"], r["fallback_reason"]) for r in rows] == [
        ("mock-primary", "failed", "watchdog_timeout"),
        ("mock-backup", "succeeded", None),
    ]
    assert rows[0]["usage_estimated"] and rows[0]["tokens_out"] > 0
    assert await pool.fetchval("SELECT final_provider FROM llm_requests") == "mock-backup"


async def test_costs_are_stored(start, pool):
    adapter = ScriptedAdapter("openai", answer(tokens_in=1000, tokens_out=100), model="gpt-4o")
    async with start(adapter) as client:
        body = (await client.post(URL, json=HELLO)).json()
    assert body["saferoute"]["cost_usd"] == pytest.approx(0.0035)
    for table in ("llm_requests", "provider_attempts"):
        assert float(await pool.fetchval(f"SELECT cost_usd FROM {table}")) == 0.0035


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("kind", "status", "type_"),
    [
        (ErrorKind.BAD_REQUEST, 400, "bad_request"),
        (ErrorKind.SERVER_ERROR, 503, "no_provider_available"),
    ],
)
async def test_failures_before_output_have_a_real_status(start, pool, stream, kind, status, type_):
    async with start(ScriptedAdapter("a", [error(kind)])) as client:
        response = await client.post(URL, json=HELLO | {"stream": stream})
    assert response.status_code == status
    body = response.json()["error"]
    assert body["type"] == type_ and body["message"]
    assert body["attempts"][0]["reason"] == kind.value
    row = await pool.fetchrow("SELECT status, error_kind FROM llm_requests")
    assert tuple(row) == ("failed", type_)


@pytest.mark.parametrize(
    "change",
    [
        {"messages": []},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [{"role": "tool", "content": "x"}]},
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
            ]
        },
        {"messages": [{"role": "user", "content": "\ud800"}]},
        {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"m": math.inf}}}]},
        {"n": 2},
        {"response_format": {"type": "json_object"}},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
        {"max_tokens": 0},
        {"messages": [{"role": "system", "content": "x"}], "saferoute": {"use_documents": True}},
    ],
)
async def test_invalid_requests_are_400_and_reach_no_provider(start, change):
    adapter = ScriptedAdapter("a")
    async with start(adapter) as client:
        response = await client.post(
            URL,
            content=json.dumps(HELLO | change),
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert adapter.calls == 0


@pytest.mark.parametrize("kind", ["application/json", "text/plain"])
async def test_bodies_that_are_not_json_objects_are_400(start, kind):
    async with start() as client:
        for content in ("{", "[1]", "hello"):
            response = await client.post(URL, content=content, headers={"content-type": kind})
            assert response.status_code == 400
            assert response.json()["error"]["type"] == "invalid_request_error"


async def test_request_translation(start):
    seen = []

    class Spy(ScriptedAdapter):
        def stream(self, request, ctx):
            seen.append(request)
            return super().stream(request, ctx)

    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    call = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call | {"extra_content": {"g": 1}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
        "tools": [
            {"type": "function", "function": {"name": n, "parameters": schema, "strict": True}}
            for n in ("weather", "other")
        ],
        "tool_choice": {"type": "function", "function": {"name": "weather"}},
        "max_completion_tokens": 50,
        "stop": "END",
        "temperature": 0.5,
        "seed": 1,
        "a_future_field": {"x": 1},
    }
    async with start(Spy("a")) as client:
        assert (await client.post(URL, json=body)).status_code == 200
    [request] = seen
    system, question, assistant, result = request.messages
    assert (system.role, question.content) == ("system", "a\nb")
    assert assistant.tool_calls[0].provider_data == {"g": 1}
    assert result.tool_call_id == "c1"
    assert [t.name for t in request.tools] == ["weather"]
    assert request.tools[0].parameters == schema
    assert (request.tool_choice, request.max_tokens, request.stop) == ("required", 50, ["END"])


@pytest.mark.parametrize(
    "call",
    [
        {"function": {"name": "f", "arguments": "[" * 100_000}},
        {"function": {"name": "f", "arguments": '{"a": 1e999}'}},
        {"function": {"name": "f", "arguments": "{}"}, "extra_content": {"anthropic": "x"}},
        {
            "function": {"name": "f", "arguments": "{}"},
            "extra_content": {"anthropic": {"thinking": [{}]}},
        },
    ],
)
async def test_a_malformed_history_cannot_open_the_circuit_for_everyone(start, call):
    adapter = make_adapter("anthropic", Upstream(fixture("anthropic_text")))
    history = [
        *HELLO["messages"],
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"} | call]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
    ]
    async with start(adapter, breaker_failure_threshold=1) as client:
        response = await client.post(URL, json=HELLO | {"messages": history})
        assert response.status_code in (200, 400)
        assert (await client.post(URL, json=HELLO)).status_code == 200


async def test_passages_do_not_invalidate_replayed_reasoning(start):
    """They change with each question, so reasoning signed after others must not be sent back."""
    upstream = Upstream(fixture("anthropic_tools"))
    async with start(make_adapter("anthropic", upstream)) as client:
        first = (await client.post(URL, json=HELLO)).json()["choices"][0]["message"]
        results = [
            {"role": "tool", "tool_call_id": c["id"], "content": "x"} for c in first["tool_calls"]
        ]
        body = HELLO | {"messages": [*HELLO["messages"], first, *results, *HELLO["messages"]]}
        await client.post(URL, json=body)
        with_documents = body | {"saferoute": {"use_documents": True}}
        answer = (await client.post(URL, json=with_documents)).json()["choices"][0]["message"]
    plain, grounded = (json.loads(r.content)["messages"] for r in upstream.requests[1:])
    assert '"thinking"' in json.dumps(plain)
    assert '"thinking"' not in json.dumps(grounded)
    # Nor is reasoning returned that no later request could use.
    assert "extra_content" in first["tool_calls"][0]
    assert all("extra_content" not in c for c in answer["tool_calls"])


# ---- Streaming ----


async def test_stream_without_events_is_pure_openai(start):
    async with start() as client:
        response = await client.post(
            URL, json=HELLO | {"stream": True, "stream_options": {"include_usage": True}}
        )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    parsed = frames(response.text)
    assert {event for event, _ in parsed} == {None}
    assert "simulated model" in assert_openai_stream(parsed)
    *others, last = chunks_of(parsed)
    assert last["choices"] == [] and last["usage"]["total_tokens"] > 0
    assert all(c["usage"] is None for c in others)


async def test_usage_is_left_out_unless_requested(start):
    async with start() as client:
        response = await client.post(URL, json=HELLO | {"stream": True})
    assert all("usage" not in c for c in chunks_of(frames(response.text)))


async def test_stream_with_events_shows_the_whole_failover(start):
    broken = ScriptedAdapter("a", [text("lost"), HANG])
    async with start(broken, ScriptedAdapter("b"), inter_token_timeout_s=0.02) as client:
        response = await client.post(URL, json=HELLO | {"stream": True}, headers=EVENTS)
    parsed = frames(response.text)
    statuses = [d for e, d in parsed if e == "status"]
    assert [s["type"] for s in statuses] == [
        "trying_provider",
        "streaming",
        "watchdog_timeout",
        "stream_reset",
        "switching_provider",
        "trying_provider",
        "streaming",
        "done",
    ]
    assert parsed[-1] == (None, "[DONE]")
    reset = next(
        i for i, (_, d) in enumerate(parsed) if d != "[DONE]" and d.get("type") == "stream_reset"
    )
    after = [d["choices"][0]["delta"].get("content") for e, d in parsed[reset:-1] if e is None]
    assert "".join(filter(None, after)) == "from b"
    done = statuses[-1]
    assert done["request_id"] == response.headers["X-Request-ID"]
    assert {"latency_ms", "first_token_ms", "tokens_in", "tokens_out", "cost_usd"} <= done.keys()
    assert [a["outcome"] for a in done["attempts"]] == ["failed", "succeeded"]


async def test_events_client_gets_a_failed_event_instead_of_a_status_code(start):
    async with start(ScriptedAdapter("a", [error(ErrorKind.SERVER_ERROR)])) as client:
        response = await client.post(URL, json=HELLO | {"stream": True}, headers=EVENTS)
    assert response.status_code == 200
    parsed = frames(response.text)
    event, failed = parsed[-2]
    assert (event, failed["type"], failed["kind"]) == ("status", "failed", "no_provider_available")
    assert parsed[-1] == (None, "[DONE]")


async def test_mid_stream_failure_ends_a_standard_stream_with_an_error(start):
    a = ScriptedAdapter("a", [text("half"), error(ErrorKind.CONNECTION)])
    b = ScriptedAdapter("b")
    async with start(a, b) as client:
        response = await client.post(URL, json=HELLO | {"stream": True})
    assert response.status_code == 200
    parsed = frames(response.text)
    assert parsed[-1][1]["error"]["type"] == "connection"
    assert (None, "[DONE]") not in parsed
    assert b.calls == 0


async def test_tool_calls_stream_in_openai_format(start):
    script = [
        ProviderChunk(tool_calls=[ToolCallDelta(0, "c1", "weather", provider_data={"sig": "s"})]),
        ProviderChunk(tool_calls=[ToolCallDelta(0, arguments='{"city":"Oslo"}')]),
        end(reason="tool_calls"),
    ]
    async with start(ScriptedAdapter("a", script)) as client:
        parsed = frames((await client.post(URL, json=HELLO | {"stream": True})).text)
        whole = (await client.post(URL, json=HELLO)).json()["choices"][0]
    assert_openai_stream(parsed)
    deltas = [c["choices"][0]["delta"] for c in chunks_of(parsed)]
    first, second = (d["tool_calls"][0] for d in deltas if "tool_calls" in d)
    assert first == {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": "weather", "arguments": ""},
        "extra_content": {"sig": "s"},
    }
    assert second == {"index": 0, "function": {"arguments": '{"city":"Oslo"}'}}
    assert whole["finish_reason"] == "tool_calls" and whole["message"]["content"] is None
    assert whole["message"]["tool_calls"][0]["function"]["arguments"] == '{"city":"Oslo"}'


# ---- Documents ----

DOCUMENT_REQUEST = {
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "How long is the refund window?"},
    ],
    "saferoute": {"use_documents": True},
}


async def test_document_answers_stream_sources_then_citations(start, user_id):
    retriever = FakeRetriever("Meals cost 60 dollars.", "The refund window is thirty days long.")
    async with start(retriever=retriever) as client:
        response = await client.post(URL, json=DOCUMENT_REQUEST | {"stream": True}, headers=EVENTS)
    parsed = frames(response.text)
    event, sources = parsed[0]
    assert event == "sources"
    assert [c["filename"] for c in sources["chunks"]] == ["doc1.md", "doc2.md"]
    assert (sources["degraded"], sources["degraded_reason"]) == (True, "embedding failed")
    assert [e for e, _ in parsed[-3:]] == ["citations", "status", None]
    cited = parsed[-3][1]
    assert "thirty days long. [2]" in cited["text"]
    assert [(c["label"], c["filename"]) for c in cited["citations"]] == [(2, "doc2.md")]
    assert retriever.queries == [(user_id, "How long is the refund window?", None)]


async def test_invalid_labels_are_removed_when_the_answer_is_buffered(start):
    adapter = ScriptedAdapter("a", answer("Thirty days [1]. Or not [9]."))
    ids = [str(uuid4())]
    options = {"saferoute": {"use_documents": True, "document_ids": ids}}
    retriever = FakeRetriever("The refund window is thirty days.")
    async with start(adapter, retriever=retriever) as client:
        body = (await client.post(URL, json=DOCUMENT_REQUEST | options)).json()
    assert body["choices"][0]["message"]["content"] == "Thirty days [1]. Or not."
    assert body["saferoute"]["removed_labels"] == [9]
    assert [c["label"] for c in body["saferoute"]["citations"]] == [1]
    assert retriever.queries[0][2] == [UUID(ids[0])]


# ---- Disconnects ----


async def disconnect_during(app, body: dict, *, spec: str, headers=(), after_output: bool) -> None:
    """Speak ASGI directly: send a request, then leave."""
    payload = json.dumps(body).encode()
    sent_body, left = False, asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if left.is_set() and spec >= "2.4":
            raise OSError("the socket is closed")
        if after_output and b"content" in message.get("body", b""):
            left.set()

    if not after_output:
        asyncio.get_running_loop().call_later(0.02, left.set)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec},
        "http_version": "1.1",
        "method": "POST",
        "path": URL,
        "raw_path": URL.encode(),
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "headers": [(b"content-type", b"application/json"), *headers],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    try:
        async with asyncio.timeout(5):
            await app(scope, receive, send)
    except Exception as exc:
        assert type(exc).__name__ == "ClientDisconnect"


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_leaving_a_stream_cancels_the_provider(start, pool, spec):
    adapter = ScriptedAdapter("a", [text("x"), 0.01, *[text("y"), 0.001] * 50, HANG])
    async with start(adapter) as client:
        await disconnect_during(client.app, HELLO | {"stream": True}, spec=spec, after_output=True)
        await client.app.state.gateway.aclose()
        assert adapter.open == 0
    assert await pool.fetchval("SELECT status FROM llm_requests") == "cancelled"


@pytest.mark.parametrize("stream", [False, True])
async def test_leaving_while_waiting_for_an_answer_cancels_the_provider(start, pool, stream):
    adapter = ScriptedAdapter("a", [HANG])
    async with start(adapter) as client:
        await disconnect_during(
            client.app, HELLO | {"stream": stream}, spec="2.3", after_output=False
        )
        await client.app.state.gateway.aclose()
        assert adapter.open == 0
    assert await pool.fetchval("SELECT status FROM llm_requests") == "cancelled"


# ---- Provider health and metrics ----


async def test_health_and_failure_control(start):
    async with start() as client:
        before = (await client.get("/api/providers/health")).json()
        assert before["mock_failure"] == "none"
        assert before["providers"][0] == {
            "name": "mock-primary",
            "model": "simulated-primary",
            "state": "closed",
            "misconfigured": False,
            "cooldown_s": 0,
            "failures_in_window": 0,
            "open_remaining_s": 0,
            "rpm": {"used": 0, "limit": None},
            "tpm": {"used": 0, "limit": None},
            "p50_ms": None,
            "p95_ms": None,
            "requests_24h": 0,
            "success_rate_24h": None,
        }
        response = await client.post("/api/providers/mock/failure", json={"mode": "server_error"})
        assert response.json() == {"mode": "server_error"}
        for _ in range(6):
            assert (await client.post(URL, json=HELLO)).status_code == 200
        body = (await client.get("/api/providers/health")).json()
        primary, backup = body["providers"]
        assert body["mock_failure"] == "server_error"
        assert primary["state"] == "open" and primary["open_remaining_s"] > 25
        assert (primary["requests_24h"], primary["success_rate_24h"]) == (5, 0)
        assert (backup["requests_24h"], backup["success_rate_24h"]) == (6, 1)
        assert backup["p95_ms"] is not None

        await client.post("/api/providers/mock/failure", json={"mode": "none"})
        assert (await client.get("/api/providers/health")).json()["providers"][0][
            "state"
        ] == "closed"
        assert (
            await client.post("/api/providers/mock/failure", json={"mode": "x"})
        ).status_code == 422


async def test_mock_failure_is_null_without_the_mock(start):
    async with start(ScriptedAdapter("a")) as client:
        assert (await client.get("/api/providers/health")).json()["mock_failure"] is None


async def test_metrics_are_computed_and_scoped_to_the_user(start, pool, user_id):
    other = await pool.fetchval("INSERT INTO users (is_guest) VALUES (true) RETURNING id")

    async def request(owner, status, latency, *attempts, age="1 minute"):
        request_id = uuid4()
        await pool.execute(
            "INSERT INTO llm_requests (id, user_id, status, latency_ms, first_token_ms, tokens_in, "
            "tokens_out, cost_usd, created_at) VALUES ($1, $2, $3, $4, $5, 10, 5, 0.5, "
            "now() - $6::text::interval)",
            request_id, owner, status, latency, latency // 10, age,
        )  # fmt: skip
        for position, (provider, outcome, reason) in enumerate(attempts, 1):
            await pool.execute(
                "INSERT INTO provider_attempts (request_id, position, provider, model, outcome, "
                "fallback_reason, latency_ms, cost_usd) VALUES ($1, $2, $3, 'm', $4, $5, $6, 0.25)",
                request_id, position, provider, outcome, reason, latency,
            )  # fmt: skip

    ok = ("b", "succeeded", None)
    await request(user_id, "succeeded", 100, ("a", "succeeded", None))
    await request(user_id, "succeeded", 200, ("a", "failed", "watchdog_timeout"), ok)
    await request(user_id, "succeeded", 300, ("a", "skipped", "circuit_open"), ok)
    await request(user_id, "failed", 9000, ("a", "failed", "watchdog_timeout"))
    await request(user_id, "cancelled", 9000, ("a", "cancelled", None))
    await request(user_id, "succeeded", 9000, ok, age="25 hours")
    await request(other, "succeeded", 9000, ok)

    async with start() as client:
        body = (await client.get("/api/metrics")).json()
        wider = (await client.get("/api/metrics", params={"hours": 100})).json()
        assert (await client.get("/api/metrics", params={"hours": 0})).status_code == 422
    assert body["scope"] == "user"
    assert body["totals"] == {
        "requests": 5,
        "succeeded": 3,
        "failed": 1,
        "cancelled": 1,
        "fallback_requests": 2,
        "tokens_in": 50,
        "tokens_out": 25,
        "cost_usd": 2.5,
    }
    assert body["latency"] == {
        "p50_ms": 200,
        "p95_ms": 290,
        "first_token_p50_ms": 20,
        "first_token_p95_ms": 29,
    }
    assert body["fallback_reasons"] == [
        {"reason": "watchdog_timeout", "count": 2},
        {"reason": "circuit_open", "count": 1},
    ]
    columns = ("provider", "attempts", "succeeded", "p50_ms", "p95_ms", "cost_usd")
    assert body["providers"] == [
        dict(zip(columns, ("a", 4, 1, 100, 100, 1.0), strict=True)),
        dict(zip(columns, ("b", 2, 2, 250, 295, 0.5), strict=True)),
    ]
    assert len(body["timeseries"]) in (24, 25)
    assert sum(b["requests"] for b in body["timeseries"]) == 5
    assert sum(b["failed"] for b in body["timeseries"]) == 1
    assert len(body["recent"]) == 5
    chained = next(r for r in body["recent"] if r["latency_ms"] == 200)
    assert chained["attempts"] == [
        {"provider": "a", "outcome": "failed", "reason": "watchdog_timeout", "latency_ms": 200},
        {"provider": "b", "outcome": "succeeded", "reason": None, "latency_ms": 200},
    ]
    assert wider["totals"]["requests"] == 6


async def test_metrics_for_a_new_user_are_empty_not_broken(start):
    async with start() as client:
        body = (await client.get("/api/metrics")).json()
    assert body["totals"]["requests"] == 0 and body["totals"]["cost_usd"] == 0
    assert body["latency"]["p50_ms"] is None
    assert body["recent"] == [] and body["providers"] == []


async def test_a_deleted_run_reference_does_not_break_the_request(pool, settings, user_id):
    """The insert fails on the unknown run, and the caller still gets the answer."""
    gateway = GatewayService(settings, [ScriptedAdapter("a")], pool)
    completion = await gateway.complete(ask(), CallContext(user_id=user_id, run_id=uuid4()))
    assert completion.text == "from a"
