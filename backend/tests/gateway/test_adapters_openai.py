import json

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
)

from app.gateway.pricing import PRICES
from app.gateway.providers._http import BILLING_COOLDOWN_S
from app.gateway.providers._stop import StopFilter
from app.gateway.providers.openai import has_profile, profile_for
from app.gateway.types import ChatRequest, ErrorKind, ProviderError, ToolCall, ToolSpec

TOOL = ToolSpec(name="search_documents", description="Search", parameters={"type": "object"})


def sse(*payloads: dict) -> bytes:
    return b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in payloads)


def delta(content: str | None = None, finish: str | None = None, **fields) -> dict:
    fields |= {"content": content} if content is not None else {}
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


async def test_request_for_a_reasoning_model():
    upstream = Upstream(fixture("openai_text"))
    request = ChatRequest(
        messages=tool_history(
            [ToolCall(id="call_a", name="search_documents", arguments='{"q":1}')]
        ),
        tools=[TOOL],
        tool_choice="required",
        temperature=0.2,
        max_tokens=50,
        stop=["END"],
    )
    await collect(make_adapter("openai", upstream), request)
    sent = upstream.requests[0]
    assert str(sent.url) == "https://api.openai.com/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {SECRET}"
    # No `stop`, `temperature` or `max_tokens`: gpt-6-luna rejects them.
    assert upstream.body == {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "Look it up"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "search_documents", "arguments": '{"q":1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "content": '{"n": 0}'},
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 50,
        "reasoning_effort": "none",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "description": "Search",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "tool_choice": "required",
    }


async def test_request_for_a_local_server():
    upstream = Upstream(fixture("openai_text"))
    request = ask(temperature=0.2, max_tokens=50, stop=["END"])
    request.messages.insert(0, tool_history([])[0])
    await collect(make_adapter("local", upstream), request)
    assert str(upstream.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in upstream.requests[0].headers
    body = upstream.body
    assert body["messages"][0]["role"] == "system"
    assert (body["temperature"], body["max_tokens"], body["stop"]) == (0.2, 50, ["END"])
    assert "reasoning_effort" not in body and "max_completion_tokens" not in body


async def test_provider_data_of_other_providers_is_not_sent():
    call = ToolCall(id="x", name="f", arguments="{}", provider_data={"gemini": {"k": "opaque"}})
    body = await sent_body("openai", ChatRequest(messages=tool_history([call])))
    assert "opaque" not in json.dumps(body)


def test_profiles():
    assert profile_for("gpt-5.4-mini-2026-03-17").context_window == 400_000
    assert profile_for("gpt-6-luna:batch").effort == "none"
    # A variant with its own rules must not borrow those of the base model.
    assert profile_for("gpt-5.5-pro").effort is None
    assert profile_for("gpt-5.4").context_window == 1_050_000
    # These models reject effort "none".
    assert profile_for("gpt-6.2-sol").effort == "low"
    assert profile_for("something-new").effort is None


@pytest.mark.parametrize("model", PRICES["openai"])
def test_every_priced_model_has_a_profile(model):
    assert has_profile(model)


async def test_reasoning_is_turned_off_for_a_model_that_only_then_accepts_tools():
    body = await sent_body("openai", ask(tools=[TOOL]), "gpt-6-sol")
    assert body["reasoning_effort"] == "none"


async def test_one_call_at_a_time():
    body = await sent_body("openai", ask(tools=[TOOL], parallel_tool_calls=False))
    assert body["parallel_tool_calls"] is False
    assert "parallel_tool_calls" not in await sent_body("openai", ask(tools=[TOOL]))


# ---- Stop sequences applied locally ----


@pytest.mark.parametrize("size", [1, 2, 3, 50])
@pytest.mark.parametrize(
    ("text", "stops", "expected"),
    [
        ("one END two", ["END"], "one "),
        ("one EN two", ["END"], "one EN two"),
        ("ends with EN", ["END"], "ends with EN"),
        ("aab", ["ab"], "a"),
        ("a\n\nb", ["\n\n", "b"], "a"),
        ("nothing", [], "nothing"),
        ("nothing", [""], "nothing"),
    ],
)
def test_stop_filter(text, stops, expected, size):
    stop = StopFilter(stops)
    shown = "".join(stop.feed(text[i : i + size]) for i in range(0, len(text), size))
    assert shown + stop.flush() == expected


async def test_after_a_stop_sequence_the_stream_still_shows_progress_and_reports_usage():
    data = sse(
        delta("Hello E"),
        delta("ND hidden"),
        delta("more"),
        delta(finish="length"),
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 9}},
    )
    chunks = await collect(make_adapter("openai", Upstream(data)), ask(stop=["END"]))
    assert text_of(chunks) == "Hello "
    assert finish_of(chunks) == ["stop"]
    assert sum(c.reasoning for c in chunks) == 2
    assert chunks[-1].usage.tokens_out == 9


# ---- Stream variants ----


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_hidden_reasoning_is_progress_but_not_text(field):
    data = sse(delta(**{field: "secret"}), delta("ok"), delta(finish="stop"))
    chunks = await collect(make_adapter("local", Upstream(data)))
    assert chunks[0].reasoning and text_of(chunks) == "ok"


async def test_tool_calls_reported_with_a_plain_stop_and_no_index():
    call = {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
    data = sse(delta(tool_calls=[call, {**call, "id": "c2"}]), delta(finish="stop"))
    chunks = await collect(make_adapter("local", Upstream(data)))
    assert [c.id for c in calls_of(chunks)] == ["c1", "c2"]
    assert finish_of(chunks) == ["tool_calls"]


@pytest.mark.parametrize("reason", ["length", "content_filter"])
async def test_finish_reasons(reason):
    chunks = await collect(make_adapter("openai", Upstream(sse(delta("x"), delta(finish=reason)))))
    assert finish_of(chunks) == [reason]


# ---- Errors ----


@pytest.mark.parametrize(
    ("status", "error", "kind"),
    [
        (400, {"code": "context_length_exceeded"}, ErrorKind.CONTEXT_LENGTH),
        (400, {"message": "This model's maximum context length is 4096"}, ErrorKind.CONTEXT_LENGTH),
        (400, {"code": "unsupported_parameter"}, ErrorKind.BAD_REQUEST),
        (400, {"code": "model_not_found"}, ErrorKind.AUTH),
        (429, {"code": "rate_limit_exceeded"}, ErrorKind.RATE_LIMITED),
        (503, {"code": "server_is_overloaded"}, ErrorKind.SERVER_ERROR),
    ],
)
async def test_error_codes(status, error, kind):
    upstream = Upstream(json.dumps({"error": error}).encode(), status=status)
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("openai", upstream))
    assert caught.value.kind is kind


@pytest.mark.parametrize(
    "error", [{"code": "credit_balance_exhausted"}, {"type": "insufficient_quota", "code": "new"}]
)
async def test_an_exhausted_balance_gets_a_long_cooldown(error):
    body = json.dumps({"error": error}).encode()
    with pytest.raises(ProviderError) as caught:
        await collect(
            make_adapter("openai", Upstream(body, status=429, headers={"retry-after": "1"}))
        )
    assert caught.value.kind is ErrorKind.RATE_LIMITED
    assert caught.value.retry_after_s == BILLING_COOLDOWN_S


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        ({"message": "boom", "type": "server_error"}, ErrorKind.SERVER_ERROR),
        ({"message": "slow", "type": "rate_limit_error"}, ErrorKind.RATE_LIMITED),
        ("plain text", ErrorKind.SERVER_ERROR),
    ],
)
async def test_an_error_inside_the_stream(error, kind):
    data = sse(delta("partial"), {"error": error})
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("openai", Upstream(data)))
    assert caught.value.kind is kind
