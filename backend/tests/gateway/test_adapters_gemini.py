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

from app.gateway.types import (
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderError,
    ToolCall,
    ToolSpec,
)


def finish_event(reason: str) -> bytes:
    candidate = {"content": {"parts": [{"text": "x"}]}, "finishReason": reason}
    return b"data: " + json.dumps({"candidates": [candidate]}).encode() + b"\n\n"


async def error_for(error: dict, status: int = 200) -> ProviderError:
    data = json.dumps({"error": error}).encode()
    if status == 200:
        data = b"data: " + data + b"\n\n"
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("gemini", Upstream(data, status=status)))
    return caught.value


async def test_request():
    upstream = Upstream(fixture("gemini_text"))
    schema = {"type": "object", "additionalProperties": False, "properties": {}}
    request = ask(
        tools=[ToolSpec(name="get_time", description="Now", parameters=schema)],
        tool_choice="required",
        temperature=0.2,
        max_tokens=50,
        stop=["END"],
    )
    request.messages.insert(0, ChatMessage(role="system", content="Be brief."))
    await collect(make_adapter("gemini", upstream), request)
    sent = upstream.requests[0]
    assert str(sent.url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:streamGenerateContent?alt=sse"
    )
    assert sent.headers["x-goog-api-key"] == SECRET
    # No `temperature`: it is deprecated and ignored.
    assert upstream.body == {
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
        "generationConfig": {
            "thinkingConfig": {"includeThoughts": True},
            "maxOutputTokens": 50,
            "stopSequences": ["END"],
        },
        "tools": [
            {
                "functionDeclarations": [
                    {"name": "get_time", "description": "Now", "parametersJsonSchema": schema}
                ]
            }
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
    }


async def test_thoughts_are_progress_but_not_text():
    chunks = await collect(make_adapter("gemini", Upstream(fixture("gemini_text"))))
    assert chunks[0].reasoning and "Greeting" not in text_of(chunks)


async def test_signature_returns_on_the_same_call_and_results_share_a_turn():
    chunks = await collect(make_adapter("gemini", Upstream(fixture("gemini_tools"))))
    calls = [ToolCall.model_validate_json(c.model_dump_json()) for c in calls_of(chunks)]
    body = await sent_body("gemini", ChatRequest(messages=tool_history(calls)))
    assert body["contents"][1:] == [
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {
                        "id": "fc_a",
                        "name": "search_documents",
                        "args": {"query": "ERR-4012"},
                    },
                    "thoughtSignature": "c2lnLUE=",
                },
                {"functionCall": {"id": "fc_b", "name": "get_time", "args": {}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "fc_a",
                        "name": "search_documents",
                        "response": {"n": 0},
                    }
                },
                {"functionResponse": {"id": "fc_b", "name": "get_time", "response": {"n": 1}}},
            ],
        },
    ]


async def test_calls_from_another_provider_get_the_documented_placeholder_once_per_step():
    calls = [ToolCall(id=i, name="f", arguments="{}") for i in ("a", "b")]
    body = await sent_body("gemini", ChatRequest(messages=tool_history(calls)))
    first, second = body["contents"][1]["parts"]
    assert first["thoughtSignature"] == "skip_thought_signature_validator"
    assert "thoughtSignature" not in second


@pytest.mark.parametrize("content", ["plain", "[1]", "3"])
async def test_tool_results_that_are_not_objects_are_wrapped(content):
    history = tool_history([ToolCall(id="a", name="f", arguments="{}")])
    history[-1].content = content
    body = await sent_body("gemini", ChatRequest(messages=history))
    result = body["contents"][-1]["parts"][0]["functionResponse"]["response"]["result"]
    assert result == (content if content == "plain" else json.loads(content))


async def test_calls_without_an_id_get_distinct_ones():
    call = {"functionCall": {"name": "f"}}
    candidate = {"content": {"parts": [call, call]}, "finishReason": "STOP"}
    data = b"data: " + json.dumps({"candidates": [candidate]}).encode() + b"\n\n"
    calls = calls_of(await collect(make_adapter("gemini", Upstream(data))))
    assert len({c.id for c in calls}) == 2 and all(c.id for c in calls)
    assert [c.arguments for c in calls] == ["{}", "{}"]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("MAX_TOKENS", "length"), ("SAFETY", "content_filter"), ("RECITATION", "content_filter")],
)
async def test_finish_reasons(reason, expected):
    chunks = await collect(make_adapter("gemini", Upstream(finish_event(reason))))
    assert finish_of(chunks) == [expected]


@pytest.mark.parametrize("reason", ["MALFORMED_FUNCTION_CALL", "OTHER", "A_FUTURE_REASON"])
async def test_a_failed_generation_is_an_error(reason):
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("gemini", Upstream(finish_event(reason))))
    assert caught.value.kind is ErrorKind.SERVER_ERROR
    assert reason in caught.value.message


async def test_a_blocked_prompt_finishes_as_filtered():
    data = b'data: {"promptFeedback": {"blockReason": "SAFETY"}}\n\n'
    assert finish_of(await collect(make_adapter("gemini", Upstream(data)))) == ["content_filter"]


async def test_an_invalid_key_is_not_blamed_on_the_caller():
    info = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}
    error = await error_for(
        {
            "code": 400,
            "status": "INVALID_ARGUMENT",
            "message": "API key not valid. Please pass a valid API key.",
            "details": [info],
        },
        400,
    )
    assert error.kind is ErrorKind.AUTH


@pytest.mark.parametrize(
    ("status", "error", "kind"),
    [
        (400, {"status": "INVALID_ARGUMENT", "message": "Bad field"}, ErrorKind.BAD_REQUEST),
        (400, {"status": "FAILED_PRECONDITION"}, ErrorKind.AUTH),
        (
            400,
            {
                "status": "INVALID_ARGUMENT",
                "message": "The input token count (2000000) exceeds the maximum number of tokens "
                "allowed (1048576).",
            },
            ErrorKind.CONTEXT_LENGTH,
        ),
        (200, {"code": 503, "status": "UNAVAILABLE"}, ErrorKind.SERVER_ERROR),
        (200, {"code": 429, "status": "RESOURCE_EXHAUSTED"}, ErrorKind.RATE_LIMITED),
    ],
)
async def test_error_statuses_before_and_inside_the_stream(status, error, kind):
    assert (await error_for(error, status)).kind is kind


async def test_retry_info_sets_the_wait():
    info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34.5s"}
    error = await error_for({"status": "RESOURCE_EXHAUSTED", "details": [info]}, 429)
    assert (error.kind, error.retry_after_s) == (ErrorKind.RATE_LIMITED, 34.5)
