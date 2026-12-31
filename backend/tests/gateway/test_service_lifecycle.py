"""Cancellation, concurrency, accounting and logging."""

import asyncio
from contextlib import aclosing
from uuid import uuid4

import pytest
from gateway_fakes import (
    HANG,
    ScriptedAdapter,
    answer,
    ask,
    end,
    error,
    make_gateway,
    now,
    run,
    state_of,
    text,
    virtual_time,
)

from app.gateway import service as service_module
from app.gateway.pricing import DEFAULT_OUTPUT_TOKENS, estimate_input_tokens
from app.gateway.providers.mock import FailureStore, MockAdapter
from app.gateway.types import (
    CallContext,
    ErrorKind,
    ProviderChunk,
    TextDelta,
    ToolCallDelta,
    Usage,
)


@pytest.fixture
def records(monkeypatch):
    saved = []

    async def save(_pool, record):
        await asyncio.sleep(0.01)  # a real insert suspends, so cancellation could interrupt it
        saved.append(record)

    monkeypatch.setattr(service_module, "write_request", save)
    return saved


async def open_breaker(gateway, name="a"):
    for _ in range(5):
        await run(gateway)
    assert (await state_of(gateway, name))["state"] == "open"
    await asyncio.sleep(30)
    assert (await state_of(gateway, name))["state"] == "half_open"


def failing(*later) -> ScriptedAdapter:
    return ScriptedAdapter("a", *[[error(ErrorKind.SERVER_ERROR)]] * 5, *later)


# ---- Half-open probe ----


@virtual_time
async def test_concurrent_requests_send_one_probe(records):
    a = failing([1, *answer("recovered")])
    gateway = make_gateway(a, ScriptedAdapter("b"))
    await open_breaker(gateway)
    outcomes = await asyncio.gather(*(run(gateway) for _ in range(20)))
    assert a.calls == 6
    assert sorted(o.text for o in outcomes) == ["from b"] * 19 + ["recovered"]
    assert (await state_of(gateway, "a"))["state"] == "closed"


@pytest.mark.parametrize("kind", [ErrorKind.BAD_REQUEST, ErrorKind.CONTEXT_LENGTH])
@virtual_time
async def test_probe_is_returned_when_the_request_was_at_fault(records, kind):
    a = failing([error(kind)], answer("recovered"))
    gateway = make_gateway(a, ScriptedAdapter("b"))
    await open_breaker(gateway)
    await run(gateway)
    assert (await state_of(gateway, "a"))["state"] == "half_open"
    assert (await run(gateway)).text == "recovered"


@virtual_time
async def test_probe_is_returned_when_the_caller_is_cancelled(records):
    a = failing([HANG], answer("recovered"))
    gateway = make_gateway(a, ScriptedAdapter("b"))
    await open_breaker(gateway)
    task = asyncio.create_task(run(gateway))
    await asyncio.sleep(1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(1)
    assert a.open == 0
    assert (await run(gateway)).text == "recovered"


@virtual_time
async def test_probe_is_returned_when_the_caller_leaves_before_the_call_starts(records):
    a = failing(answer("recovered"))
    gateway = make_gateway(a)
    await open_breaker(gateway)
    async with aclosing(gateway.stream(ask(), CallContext())) as events:
        assert (await anext(events)).type == "trying_provider"
    assert a.calls == 5
    assert (await run(gateway)).text == "recovered"


@virtual_time
async def test_failed_probe_reopens(records):
    gateway = make_gateway(ScriptedAdapter("a", [error(ErrorKind.SERVER_ERROR)]))
    await open_breaker(gateway)
    await run(gateway)
    assert (await state_of(gateway, "a"))["state"] == "open"


# ---- Leaving early ----


@pytest.mark.parametrize("how", ["close", "cancel"])
@virtual_time
async def test_leaving_mid_stream_closes_upstream_corrects_budget_and_logs(records, how):
    a = ScriptedAdapter("a", [text("x" * 40), HANG])
    open_stream, kept = a.stream, []
    # Holding a reference stops garbage collection from closing the stream for us.
    a.stream = lambda *args: kept.append(open_stream(*args)) or kept[-1]
    gateway = make_gateway(a, provider_limits={"a": {"tpm": 100_000}})
    request = ask("question")

    async def consume():
        async with aclosing(gateway.stream(request, CallContext())) as events:
            async for event in events:
                if isinstance(event, TextDelta) and how == "close":
                    return

    task = asyncio.create_task(consume())
    await asyncio.sleep(1)
    if how == "cancel":
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await gateway.aclose()

    assert a.open == 0
    [record] = records
    assert record.status == "cancelled"
    [attempt] = record.attempts
    assert (attempt.outcome, attempt.reason, attempt.usage_estimated) == ("cancelled", None, True)
    expected = estimate_input_tokens(request) + 10
    assert attempt.usage.tokens_in + attempt.usage.tokens_out == expected
    health = await state_of(gateway, "a")
    assert health["tpm"]["used"] == expected < DEFAULT_OUTPUT_TOKENS
    assert health["failures_in_window"] == 0


@virtual_time
async def test_repeated_cancellation_cannot_interrupt_cleanup(records):
    a = ScriptedAdapter("a", [text("x"), HANG])
    gateway = make_gateway(a)
    task = asyncio.create_task(run(gateway))
    await asyncio.sleep(1)
    for _ in range(5):
        task.cancel()
        await asyncio.sleep(0)
    await asyncio.gather(task, return_exceptions=True)
    await gateway.aclose()
    assert a.open == 0
    assert [r.status for r in records] == ["cancelled"]


@virtual_time
async def test_a_failing_or_hanging_log_does_not_lose_the_answer(monkeypatch):
    async def broken(_pool, _record):
        raise OSError("database is down")

    async def hanging(_pool, _record):
        await asyncio.sleep(3600)

    for write in (broken, hanging):
        monkeypatch.setattr(service_module, "write_request", write)
        start = now()
        assert (await run(make_gateway(ScriptedAdapter("a")))).completion.text == "from a"
        assert now() - start <= service_module.CLEANUP_WAIT_S + 0.01


@virtual_time
async def test_an_upstream_that_will_not_close_does_not_block_failover():
    class Unclosable:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise error(ErrorKind.CONNECTION)

        async def aclose(self):
            await asyncio.Event().wait()

    a = ScriptedAdapter("a")
    a.stream = lambda request, ctx: Unclosable()
    start = now()
    assert (await run(make_gateway(a, ScriptedAdapter("b")))).text == "from b"
    assert now() - start <= service_module.CLEANUP_WAIT_S + 0.01

    b = ScriptedAdapter("b")
    outcome = await run(make_gateway(a, b, request_deadline_s=3))
    assert outcome.error.kind == "deadline"
    assert outcome.statuses.count("trying_provider") == 1, "nothing may start after the deadline"


# ---- Budget races ----


@virtual_time
async def test_concurrent_requests_cannot_overbook_the_budget(records):
    a = ScriptedAdapter("a", [1, *answer()])
    limit = 3 * (DEFAULT_OUTPUT_TOKENS + 100)
    gateway = make_gateway(
        a, ScriptedAdapter("b"), provider_limits={"a": {"tpm": limit}}, rate_buffer_ratio=1.0
    )
    await asyncio.gather(*(run(gateway) for _ in range(10)))
    assert a.calls == 3
    # Corrected from the reservation to the 15 tokens each call reported.
    assert (await state_of(gateway, "a"))["tpm"]["used"] == 45


@virtual_time
async def test_refused_calls_return_their_tokens(records):
    a = ScriptedAdapter("a", [error(ErrorKind.RATE_LIMITED)])
    gateway = make_gateway(a, ScriptedAdapter("b"))
    await run(gateway)
    health = await state_of(gateway, "a")
    assert (health["rpm"]["used"], health["tpm"]["used"]) == (1, 0)


# ---- Accounting and records ----


@virtual_time
async def test_usage_and_cost_cover_every_attempt(records):
    broken = [
        ProviderChunk(usage=Usage(900, 1)),
        text("y" * 400),
        error(ErrorKind.CONNECTION),
    ]
    a = ScriptedAdapter("anthropic", broken, model="claude-opus-5-6")
    b = ScriptedAdapter("openai", answer(tokens_in=1000, tokens_out=200), model="gpt-4o")
    outcome = await run(make_gateway(a, b), allow_reset=True)
    [record] = records
    first, second = record.attempts
    assert (first.usage.tokens_in, first.usage.tokens_out) == (900, 100)
    assert first.usage_estimated and not second.usage_estimated
    assert first.cost_usd == pytest.approx((900 * 4 + 100 * 20) / 1e6)
    assert second.cost_usd == pytest.approx((1000 * 2.5 + 200 * 10) / 1e6)
    done, completion = outcome.status("done"), outcome.completion
    assert done["cost_usd"] == completion.cost_usd == first.cost_usd + second.cost_usd
    assert (done["tokens_in"], done["tokens_out"], completion.total_tokens) == (1900, 300, 2200)
    assert completion.usage.tokens_in == 1000


@virtual_time
async def test_success_without_a_usage_report_is_estimated(records):
    a = ScriptedAdapter("a", [text("z" * 40), ProviderChunk(finish_reason="stop")])
    await run(make_gateway(a))
    [attempt] = records[0].attempts
    assert attempt.outcome == "succeeded" and attempt.usage_estimated
    assert attempt.usage.tokens_out == 10


@virtual_time
async def test_hidden_reasoning_counts_when_usage_was_never_reported(records):
    thinking = ProviderChunk(reasoning=True, reasoning_chars=40_000)
    adapter = ScriptedAdapter("anthropic", [thinking, HANG], model="claude-opus-5-6")
    task = asyncio.create_task(run(make_gateway(adapter)))
    await asyncio.sleep(1)
    task.cancel()
    await asyncio.wait({task})
    [attempt] = records[0].attempts
    assert attempt.outcome == "cancelled"
    assert attempt.usage.tokens_out == 10_000
    assert attempt.cost_usd == pytest.approx(0.20, abs=0.001)


@virtual_time
async def test_record_is_saved_before_the_final_events(records):
    async with aclosing(make_gateway(ScriptedAdapter("a")).stream(ask(), CallContext())) as events:
        async for event in events:
            if getattr(event, "type", None) == "done":
                assert [r.status for r in records] == ["succeeded"]
                break
    assert len(records) == 1, "leaving after success must not log a second time"


@virtual_time
async def test_timings(records):
    slow = [2, text("a"), 3, end()]
    gateway = make_gateway(ScriptedAdapter("a", [HANG]), ScriptedAdapter("b", slow))
    await run(gateway)
    [record] = records
    assert record.first_token_ms == pytest.approx(12_000, abs=20)
    assert record.latency_ms == pytest.approx(15_000, abs=20)
    assert [a.latency_ms for a in record.attempts] == [
        pytest.approx(10_000, abs=20),
        pytest.approx(5_000, abs=20),
    ]


@virtual_time
async def test_requested_model_is_made_safe_to_store(records):
    await run(make_gateway(ScriptedAdapter("a")), ask(model="bad\x00\ud800name" + "x" * 500))
    assert records[0].requested_model == ("badname" + "x" * 500)[:200]


# ---- Tool calls and buffered mode ----


@virtual_time
async def test_tool_calls_are_assembled_and_normalised():
    fragments = [
        ProviderChunk(tool_calls=[ToolCallDelta(0, None, "search")]),
        ProviderChunk(tool_calls=[ToolCallDelta(0, arguments='{"q":')]),
        ProviderChunk(tool_calls=[ToolCallDelta(0, arguments="1}")]),
        ProviderChunk(tool_calls=[ToolCallDelta(1, "id1", "now", provider_data={"x": 1})]),
        end(),
    ]
    outcome = await run(make_gateway(ScriptedAdapter("a", fragments)))
    first, second = outcome.completion.tool_calls
    assert (first.name, first.arguments) == ("search", '{"q":1}')
    assert first.id == outcome.tool_deltas[0].id and first.id.startswith("call_")
    assert (second.id, second.arguments, second.provider_data) == ("id1", "{}", {"x": 1})
    assert "".join(d.arguments for d in outcome.tool_deltas if d.index == 1) == "{}"
    assert outcome.completion.finish_reason == "tool_calls"


@virtual_time
async def test_one_call_at_a_time_even_if_the_provider_makes_more():
    calls = [ToolCallDelta(0, "a", "f", "{"), ToolCallDelta(1, "b", "g", "{}")]
    more = ProviderChunk(tool_calls=[ToolCallDelta(0, arguments="}"), ToolCallDelta(2, "c", "h")])
    script = [ProviderChunk(tool_calls=calls), more, end()]
    outcome = await run(make_gateway(ScriptedAdapter("a", script)), ask(parallel_tool_calls=False))
    [call] = outcome.completion.tool_calls
    assert (call.id, call.arguments) == ("a", "{}")
    assert {delta.index for delta in outcome.tool_deltas} == {0}


@virtual_time
async def test_complete_fails_over_after_partial_output():
    a = ScriptedAdapter("a", [text("part"), HANG])
    completion = await make_gateway(a, ScriptedAdapter("b")).complete(ask(), CallContext())
    assert completion.text == "from b"


# ---- Per-user isolation of injected failures ----


@virtual_time
async def test_injected_failures_affect_only_the_user_who_set_them():
    failures = FailureStore()
    gateway = make_gateway(
        *(MockAdapter(n, failures=failures) for n in ("mock-primary", "mock-backup"))
    )
    breaker_user, other = uuid4(), uuid4()
    failures.set(breaker_user, "auth")
    assert (await run(gateway, user_id=breaker_user)).completion.provider == "mock-backup"
    assert (await state_of(gateway, "mock-primary", breaker_user))["misconfigured"]
    assert (await run(gateway, user_id=other)).completion.provider == "mock-primary"
    failures.set(breaker_user, "none")
    await gateway.reset_provider("mock-primary", breaker_user)
    assert (await run(gateway, user_id=breaker_user)).completion.provider == "mock-primary"
