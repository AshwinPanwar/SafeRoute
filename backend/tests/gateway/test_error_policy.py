"""One test for each row of the error policy table (architecture 3.3), plus its corner cases."""

import asyncio

import pytest
from gateway_fakes import (
    HANG,
    KEEP_ALIVE,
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

from app.gateway.types import ErrorKind, ProviderChunk, ToolCallDelta, ToolSpec


def reasons(outcome) -> list[tuple]:
    attempts = outcome.error.attempts if outcome.error else outcome.status("done")["attempts"]
    return [(a["provider"], a["outcome"], a["reason"]) for a in attempts]


@virtual_time
async def test_success_on_the_first_provider():
    a, b = ScriptedAdapter("a"), ScriptedAdapter("b")
    outcome = await run(make_gateway(a, b))
    assert outcome.statuses == ["trying_provider", "streaming", "done"]
    assert outcome.text == "from a"
    assert (outcome.completion.provider, outcome.completion.text) == ("a", "from a")
    assert b.calls == 0


@virtual_time
async def test_malformed_request_returns_400_at_once():
    a = ScriptedAdapter("a", [error(ErrorKind.BAD_REQUEST, status=400)])
    b = ScriptedAdapter("b")
    gateway = make_gateway(a, b)
    outcome = await run(gateway)
    assert (outcome.error.status, outcome.error.kind) == (400, "bad_request")
    assert outcome.error.message == "upstream bad_request"
    assert outcome.statuses == ["trying_provider", "failed"]
    assert b.calls == 0
    assert (await state_of(gateway, "a"))["failures_in_window"] == 0


@virtual_time
async def test_context_length_tries_only_larger_windows():
    too_long = [error(ErrorKind.CONTEXT_LENGTH, status=400)]
    a = ScriptedAdapter("a", too_long, context_window=100)
    same = ScriptedAdapter("same", context_window=100)
    larger = ScriptedAdapter("larger", too_long, context_window=200)
    between = ScriptedAdapter("between", context_window=150)
    largest = ScriptedAdapter("largest", context_window=300)
    gateway = make_gateway(a, same, larger, between, largest)
    outcome = await run(gateway)
    assert reasons(outcome) == [
        ("a", "failed", "context_length"),
        ("same", "skipped", "context_too_small"),
        ("larger", "failed", "context_length"),
        ("between", "skipped", "context_too_small"),
        ("largest", "succeeded", None),
    ]
    assert same.calls == between.calls == 0
    assert (await state_of(gateway, "a"))["failures_in_window"] == 0


@virtual_time
async def test_context_length_with_nothing_larger_explains_itself():
    a = ScriptedAdapter("a", [error(ErrorKind.CONTEXT_LENGTH)])
    outcome = await run(make_gateway(a, ScriptedAdapter("b")))
    assert (outcome.error.status, outcome.error.kind) == (503, "context_length")


@virtual_time
async def test_auth_failure_skips_the_provider_until_config_changes():
    a = ScriptedAdapter("a", [error(ErrorKind.AUTH, status=401)], answer("fixed"))
    gateway = make_gateway(a, ScriptedAdapter("b"))
    assert reasons(await run(gateway))[0] == ("a", "failed", "auth")
    assert reasons(await run(gateway))[0] == ("a", "skipped", "misconfigured")
    assert a.calls == 1
    health = await state_of(gateway, "a")
    assert health["misconfigured"] and health["failures_in_window"] == 0
    await gateway.reset_provider("a")
    assert (await run(gateway)).text == "fixed"


@virtual_time
async def test_rate_limit_cools_down_for_retry_after():
    limited = [error(ErrorKind.RATE_LIMITED, status=429, retry_after_s=7)]
    a = ScriptedAdapter("a", limited, answer("back"))
    gateway = make_gateway(a, ScriptedAdapter("b"))
    assert (await run(gateway)).text == "from b"
    await asyncio.sleep(6.9)
    assert reasons(await run(gateway))[0] == ("a", "skipped", "cooldown")
    await asyncio.sleep(0.2)
    assert (await run(gateway)).text == "back"


@pytest.mark.parametrize("kind", [ErrorKind.SERVER_ERROR, ErrorKind.CONNECTION])
@virtual_time
async def test_outages_switch_once_and_open_the_breaker(kind):
    a = ScriptedAdapter("a", [error(kind)])
    gateway = make_gateway(a, ScriptedAdapter("b"))
    for _ in range(5):
        outcome = await run(gateway)
        assert outcome.text == "from b"
        assert outcome.status("switching_provider") == {
            "from": "a",
            "to": "b",
            "reason": kind.value,
        }
    assert a.calls == 5, "each request tries a provider at most once"
    assert (await state_of(gateway, "a"))["state"] == "open"
    skipped = await run(gateway)
    assert reasons(skipped)[0] == ("a", "skipped", "circuit_open")
    assert skipped.status("switching_provider")["reason"] == "circuit_open"
    assert a.calls == 5


@virtual_time
async def test_watchdog_before_the_first_token_cancels_then_switches():
    a = ScriptedAdapter("a", [3, KEEP_ALIVE] * 100)
    gateway = make_gateway(a, ScriptedAdapter("b"))
    start = now()
    outcome = await run(gateway)
    assert now() - start == pytest.approx(10)
    assert outcome.statuses == [
        "trying_provider",
        "watchdog_timeout",
        "switching_provider",
        "trying_provider",
        "streaming",
        "done",
    ]
    assert outcome.status("watchdog_timeout") == {
        "provider": "a",
        "phase": "first_token",
        "timeout_s": 10,
    }
    assert a.open == 0, "the upstream call must really be closed"
    assert (await state_of(gateway, "a"))["failures_in_window"] == 1


@virtual_time
async def test_stall_after_tokens_resets_an_opted_in_client():
    a = ScriptedAdapter("a", [text("par"), text("tial"), HANG])
    outcome = await run(make_gateway(a, ScriptedAdapter("b")), allow_reset=True)
    assert outcome.statuses == [
        "trying_provider",
        "streaming",
        "watchdog_timeout",
        "stream_reset",
        "switching_provider",
        "trying_provider",
        "streaming",
        "done",
    ]
    assert outcome.status("watchdog_timeout")["phase"] == "inter_token"
    assert outcome.text == outcome.completion.text == "from b"
    assert a.open == 0


@pytest.mark.parametrize(
    "partial", [text("partial"), ProviderChunk(tool_calls=[ToolCallDelta(0, "c", "f")])]
)
@virtual_time
async def test_failure_after_output_is_an_error_for_a_standard_client(partial):
    b = ScriptedAdapter("b")
    a = ScriptedAdapter("a", [partial, error(ErrorKind.CONNECTION)])
    gateway = make_gateway(a, b)
    outcome = await run(gateway, allow_reset=False)
    assert outcome.error.kind == "connection"
    assert "stream_reset" not in outcome.statuses
    assert b.calls == 0
    assert (await state_of(gateway, "a"))["failures_in_window"] == 1


@virtual_time
async def test_no_reset_is_sent_when_nobody_can_restart_the_answer():
    broken = [text("x"), error(ErrorKind.CONNECTION)]
    outcome = await run(make_gateway(ScriptedAdapter("a", broken)), allow_reset=True)
    assert outcome.statuses == ["trying_provider", "streaming", "failed"]


@virtual_time
async def test_each_provider_with_partial_output_is_reset_separately():
    broken = [text("x"), error(ErrorKind.CONNECTION)]
    gateway = make_gateway(
        ScriptedAdapter("a", broken), ScriptedAdapter("b", broken), ScriptedAdapter("c")
    )
    outcome = await run(gateway, allow_reset=True)
    assert outcome.statuses.count("stream_reset") == 2
    assert outcome.text == "from c"


@virtual_time
async def test_no_provider_left_returns_503_with_a_summary():
    gateway = make_gateway(
        ScriptedAdapter("a", [error(ErrorKind.SERVER_ERROR)]),
        ScriptedAdapter("b", [error(ErrorKind.RATE_LIMITED)]),
    )
    outcome = await run(gateway)
    assert (outcome.error.status, outcome.error.kind) == (503, "no_provider_available")
    assert reasons(outcome) == [("a", "failed", "server_error"), ("b", "failed", "rate_limited")]
    assert outcome.status("failed")["attempts"] == outcome.error.attempts


@virtual_time
async def test_no_providers_configured():
    outcome = await run(make_gateway())
    assert outcome.error.status == 503
    assert outcome.error.attempts == []


@virtual_time
async def test_deadline_caps_all_attempts_together():
    a = ScriptedAdapter("a", [HANG])
    b = ScriptedAdapter("b", [HANG])
    c = ScriptedAdapter("c")
    gateway = make_gateway(a, b, c, request_deadline_s=15)
    start = now()
    outcome = await run(gateway)
    assert now() - start == pytest.approx(15)
    assert (outcome.error.status, outcome.error.kind) == (503, "deadline")
    assert reasons(outcome) == [("a", "failed", "watchdog_timeout"), ("b", "failed", "deadline")]
    assert c.calls == 0 and b.open == 0
    assert (await state_of(gateway, "b"))["failures_in_window"] == 0


@virtual_time
async def test_model_specific_timeouts():
    a = ScriptedAdapter("a", [40, *answer("slow thinker")], model="reasoner")
    timeouts = {"reasoner": {"first_token_s": 45}}
    assert (await run(make_gateway(a, model_timeouts=timeouts))).text == "slow thinker"


@virtual_time
async def test_skipped_for_rate_budget():
    a = ScriptedAdapter("a")
    gateway = make_gateway(a, ScriptedAdapter("b"), provider_limits={"a": {"rpm": 2}})
    await run(gateway)
    assert reasons(await run(gateway))[0] == ("a", "skipped", "rate_budget")
    assert a.calls == 1


@virtual_time
async def test_a_model_without_tool_support_is_skipped_only_when_tools_are_offered():
    a, b = ScriptedAdapter("a"), ScriptedAdapter("b")
    a.supports_tools = False
    gateway = make_gateway(a, b)
    outcome = await run(gateway, ask(tools=[ToolSpec(name="f")]))
    assert reasons(outcome) == [("a", "skipped", "tools_unsupported"), ("b", "succeeded", None)]
    assert (await run(gateway)).completion.provider == "a"


@virtual_time
async def test_empty_answer_fails_over_without_blaming_the_provider():
    a = ScriptedAdapter("a", [end()])
    gateway = make_gateway(a, ScriptedAdapter("b"))
    outcome = await run(gateway)
    assert outcome.text == "from b"
    assert reasons(outcome)[0] == ("a", "failed", "server_error")
    assert (await state_of(gateway, "a"))["failures_in_window"] == 0


@pytest.mark.parametrize("reason", ["length", "content_filter"])
@virtual_time
async def test_empty_answers_with_an_explanation_are_returned(reason):
    outcome = await run(make_gateway(ScriptedAdapter("a", [end(reason=reason)])))
    assert (outcome.completion.text, outcome.completion.finish_reason) == ("", reason)


@virtual_time
async def test_preferred_provider_or_model_goes_first_and_unknown_names_are_tolerated():
    for wanted, expected in [("b", "b"), ("c-model", "c"), ("gpt-unknown", "a"), ("auto", "a")]:
        gateway = make_gateway(*(ScriptedAdapter(n) for n in "abc"))
        assert (await run(gateway, ask(model=wanted))).completion.provider == expected
