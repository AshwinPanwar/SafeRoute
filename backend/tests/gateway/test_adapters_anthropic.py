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
    usage_of,
)

from app.gateway.providers._http import BILLING_COOLDOWN_S
from app.gateway.types import (
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderError,
    ToolCall,
    ToolSpec,
)

TOOL = ToolSpec(name="search_documents", description="Search", parameters={"type": "object"})


async def error_for(body: dict, status: int = 200) -> ProviderError:
    data = json.dumps(body).encode()
    if status == 200:
        data = b"event: error\ndata: " + data + b"\n\n"
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("anthropic", Upstream(data, status=status)))
    return caught.value


async def test_request():
    upstream = Upstream(fixture("anthropic_text"))
    request = ChatRequest(
        messages=[
            ChatMessage(role="system", content="Be brief."),
            ChatMessage(role="user", content="One"),
            ChatMessage(role="user", content="Two"),
            ChatMessage(role="user", content="  "),
        ],
        tools=[TOOL],
        tool_choice="required",
        temperature=0.2,
        stop=["END", "\n"],
    )
    await collect(make_adapter("anthropic", upstream), request)
    sent = upstream.requests[0]
    assert str(sent.url) == "https://api.anthropic.com/v1/messages"
    assert sent.headers["x-api-key"] == SECRET
    assert sent.headers["anthropic-version"] == "2026-10-21"
    # No `temperature`: this API version rejects it.
    assert upstream.body == {
        "model": "claude-haiku-5-5",
        "max_tokens": 16_000,
        "system": "Be brief.",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "One"}, {"type": "text", "text": "Two"}],
            }
        ],
        "stream": True,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "stop_sequences": ["END"],
        "tools": [
            {
                "name": "search_documents",
                "description": "Search",
                "input_schema": {"type": "object"},
                "eager_input_streaming": True,
            }
        ],
        "tool_choice": {"type": "any"},
    }


@pytest.mark.parametrize(
    ("model", "thinks", "forced"),
    [
        ("claude-haiku-5-5", True, "any"),
        ("claude-opus-5-6", True, "auto"),
        ("claude-sonnet-5-5", True, "auto"),
        ("claude-opus-5", True, "any"),
        ("claude-sonnet-4-6", True, "any"),
        ("claude-haiku-4-5", False, "any"),
        ("claude-haiku-4-5-20251001", False, "any"),
    ],
)
async def test_model_differences(model, thinks, forced):
    body = await sent_body("anthropic", ask(tools=[TOOL], tool_choice="required"), model)
    assert ("thinking" in body) is thinks
    assert body["tool_choice"] == {"type": forced}


async def test_history_from_another_provider():
    calls = [
        ToolCall(
            id="functions.search:0",
            name="search_documents",
            arguments='{"q": 1}',
            provider_data={"gemini": {"thought_signature": "opaque"}},
        ),
        ToolCall(id="call_b", name="get_time", arguments='{"broken'),
    ]
    messages = [*tool_history(calls, text="Checking."), ChatMessage(role="user", content="And?")]
    body = await sent_body("anthropic", ChatRequest(messages=messages))
    assert body["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {
                    "type": "tool_use",
                    "id": "functions_search_0",
                    "name": "search_documents",
                    "input": {"q": 1},
                },
                {
                    "type": "tool_use",
                    "id": "call_b",
                    "name": "get_time",
                    "input": {"_invalid_arguments": '{"broken'},
                },
            ],
        },
        {
            # Both results share one turn, ahead of the user's new text.
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "functions_search_0",
                    "content": '{"n": 0}',
                },
                {"type": "tool_result", "tool_use_id": "call_b", "content": '{"n": 1}'},
                {"type": "text", "text": "And?"},
            ],
        },
    ]


async def test_thinking_returns_unmodified_and_in_its_original_place():
    chunks = await collect(make_adapter("anthropic", Upstream(fixture("anthropic_tools"))))
    assert "Need the" not in text_of(chunks)
    assert any(c.reasoning for c in chunks)
    # The agent stores tool calls as JSON between turns.
    calls = [ToolCall.model_validate_json(c.model_dump_json()) for c in calls_of(chunks)]
    history = tool_history(calls, text=text_of(chunks))
    body = await sent_body("anthropic", ChatRequest(messages=history))
    assert body["messages"][1]["content"] == [
        {"type": "text", "text": "Let me look."},
        {"type": "thinking", "thinking": "Need the error code.", "signature": "EqQBCgIYAhIM"},
        {
            "type": "tool_use",
            "id": "toolu_a",
            "name": "search_documents",
            "input": {"query": "ERR-4012"},
        },
        {"type": "tool_use", "id": "toolu_b", "name": "get_time", "input": {}},
    ]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
        ("a_future_reason", "stop"),
    ],
)
async def test_finish_reasons(reason, expected):
    data = fixture("anthropic_text").replace(b"end_turn", reason.encode())
    assert finish_of(await collect(make_adapter("anthropic", Upstream(data)))) == [expected]


async def test_final_usage_may_restate_the_input():
    data = fixture("anthropic_text").replace(
        b'"usage": {"output_tokens": 15}', b'"usage": {"input_tokens": 30, "output_tokens": 15}'
    )
    assert usage_of(await collect(make_adapter("anthropic", Upstream(data)))) == (430, 15)


@pytest.mark.parametrize(
    ("type_", "kind"),
    [
        ("overloaded_error", ErrorKind.SERVER_ERROR),
        ("api_error", ErrorKind.SERVER_ERROR),
        ("rate_limit_error", ErrorKind.RATE_LIMITED),
        ("invalid_request_error", ErrorKind.BAD_REQUEST),
        ("a_future_error", ErrorKind.SERVER_ERROR),
    ],
)
async def test_an_error_inside_the_stream(type_, kind):
    error = await error_for({"type": "error", "error": {"type": type_, "message": "Overloaded"}})
    assert error.kind is kind


async def test_an_oversized_prompt():
    message = "prompt is too long: 1000001 tokens > 1000000 maximum"
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    assert (await error_for(body, 400)).kind is ErrorKind.CONTEXT_LENGTH


async def test_a_spend_cap_gets_a_long_cooldown():
    details = {"error_code": "enforced_spend_limit_reached"}
    body = {"type": "error", "error": {"type": "rate_limit_error", "details": details}}
    error = await error_for(body, 429)
    assert (error.kind, error.retry_after_s) == (ErrorKind.RATE_LIMITED, BILLING_COOLDOWN_S)


@pytest.mark.parametrize("scope", ["", "workspace "])
async def test_a_limit_set_by_the_owner_fails_over_although_it_is_a_400(scope):
    message = f"You have reached your specified {scope}API usage limits. You will regain access"
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    error = await error_for(body, 400)
    assert (error.kind, error.retry_after_s) == (ErrorKind.RATE_LIMITED, BILLING_COOLDOWN_S)


# ---- Later instructions ----


def turns(body: dict) -> list[tuple[str, str]]:
    return [
        (m["role"], " | ".join(b.get("text") or b["type"] for b in m["content"]))
        for m in body["messages"]
    ]


@pytest.mark.parametrize(
    ("model", "ending"),
    [
        ("claude-haiku-5-5", [("user", "tool_result"), ("system", "Final turn.")]),
        ("claude-sonnet-5", [("user", "tool_result | Final turn.")]),
    ],
)
async def test_a_later_instruction_leaves_the_signed_prefix_unchanged(model, ending):
    thinking = {"type": "thinking", "thinking": "Hm", "signature": "s"}
    data = {"anthropic": {"thinking": [{"block": thinking, "text_offset": 0}]}}
    call = ToolCall(id="a", name="search_documents", arguments="{}", provider_data=data)
    history = tool_history([call])
    before = await sent_body("anthropic", ChatRequest(messages=history), model)
    history = [*history, ChatMessage(role="system", content="Final turn.")]
    after = await sent_body("anthropic", ChatRequest(messages=history), model)
    assert after["system"] == before["system"] == "Be brief."
    assert after["messages"][1] == before["messages"][1]
    assert after["messages"][1]["content"][0] == thinking
    assert turns(after)[2:] == ending


async def test_an_instruction_waits_for_the_end_of_the_user_turn():
    """The API accepts a system turn only between a user turn and an assistant turn."""
    roles = ["user", "assistant", "system", "user", "assistant", "user"]
    messages = [ChatMessage(role=role, content=f"{role} {i}") for i, role in enumerate(roles)]
    assert turns(await sent_body("anthropic", ChatRequest(messages=messages))) == [
        ("user", "user 0"),
        ("assistant", "assistant 1"),
        ("user", "user 3"),
        ("system", "system 2"),
        ("assistant", "assistant 4"),
        ("user", "user 5"),
    ]


# ---- Options the API cannot take as they are ----


@pytest.mark.parametrize("size", [1, 1000])
async def test_a_blank_stop_sequence_is_applied_locally(size):
    data = fixture("anthropic_text").replace("世界".encode(), b"\\n\\nmore")
    upstream = Upstream(data, size=size)
    chunks = await collect(make_adapter("anthropic", upstream), ask(stop=["\n\n"]))
    assert text_of(chunks) == "Héllo "
    assert finish_of(chunks) == ["stop"]
    assert usage_of(chunks) == (425, 15)


async def test_no_tool_call_follows_a_blank_stop_sequence():
    data = fixture("anthropic_tools").replace(b"look.", b"look.\\n\\n")
    chunks = await collect(make_adapter("anthropic", Upstream(data)), ask(stop=["\n\n"]))
    assert text_of(chunks) == "Let me look."
    assert calls_of(chunks) == [] and finish_of(chunks) == ["stop"]


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("auto", {"type": "auto", "disable_parallel_tool_use": True}), ("none", {"type": "none"})],
)
async def test_one_call_at_a_time(choice, expected):
    request = ask(tools=[TOOL], tool_choice=choice, parallel_tool_calls=False)
    assert (await sent_body("anthropic", request))["tool_choice"] == expected
