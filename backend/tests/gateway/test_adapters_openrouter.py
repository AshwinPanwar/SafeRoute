"""Shapes are taken from OpenRouter's documentation, not recorded from the live service."""

import json

import pytest
from adapter_helpers import SECRET, Upstream, ask, collect, make_adapter, text_of
from gateway_fakes import make_gateway

from app.gateway.pricing import estimate_cost
from app.gateway.providers._http import BILLING_COOLDOWN_S
from app.gateway.types import CallContext, ErrorKind, ProviderError, Usage


def sse(*payloads: dict) -> bytes:
    return b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in payloads)


def chunk(content: str = "", finish: str | None = None, **fields) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]} | (
        fields
    )


USAGE = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2, "cost": 0.0042}}
ANSWER = b": OPENROUTER PROCESSING\n\n" + sse(chunk("Hi"), chunk("", "stop"), USAGE)


async def failure(upstream: Upstream) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        await collect(make_adapter("openrouter", upstream))
    return caught.value


def refused(status: int, headers: dict | None = None, **error) -> Upstream:
    body = json.dumps({"error": {"code": status, "message": "no", **error}}).encode()
    return Upstream(body, status=status, headers=headers)


async def test_request_and_reported_cost():
    upstream = Upstream(ANSWER)
    chunks = await collect(make_adapter("openrouter", upstream), ask(max_tokens=5))
    sent = upstream.requests[0]
    assert str(sent.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {SECRET}"
    assert upstream.body["model"] == "openai/gpt-6-luna"
    assert upstream.body["max_tokens"] == 5
    assert upstream.body["reasoning"] == {"effort": "none"}
    assert text_of(chunks) == "Hi"
    assert [c.usage for c in chunks if c.usage] == [Usage(9, 2, 0.0042)]


async def test_other_vendors_keep_their_default_reasoning():
    upstream = Upstream(ANSWER)
    await collect(make_adapter("openrouter", upstream, "z-ai/glm-5.3:free"))
    assert "reasoning" not in upstream.body


@pytest.mark.parametrize(
    ("status", "error", "kind"),
    [
        (400, {"metadata": {"error_type": "context_length_exceeded"}}, ErrorKind.CONTEXT_LENGTH),
        (400, {"metadata": {"error_type": "invalid_request"}}, ErrorKind.BAD_REQUEST),
        (401, {}, ErrorKind.AUTH),
        (403, {"metadata": {"error_type": "permission_denied"}}, ErrorKind.AUTH),
        (403, {"metadata": {"error_type": "content_policy_violation"}}, ErrorKind.BAD_REQUEST),
        (403, {"metadata": {"reasons": ["x"], "flagged_input": "y"}}, ErrorKind.BAD_REQUEST),
        (404, {}, ErrorKind.AUTH),
        (429, {}, ErrorKind.RATE_LIMITED),
        (502, {}, ErrorKind.SERVER_ERROR),
        (503, {"metadata": {"error_type": "provider_overloaded"}}, ErrorKind.SERVER_ERROR),
    ],
)
async def test_error_kinds(status, error, kind):
    assert (await failure(refused(status, **error))).kind is kind


@pytest.mark.parametrize(
    "upstream",
    [refused(402), refused(403, metadata={"limit_source": "openrouter_key_limit"})],
    ids=["no credit", "key limit"],
)
async def test_spent_credit_cools_down_for_long(upstream):
    error = await failure(upstream)
    assert (error.kind, error.retry_after_s) == (ErrorKind.RATE_LIMITED, BILLING_COOLDOWN_S)


async def test_too_much_in_flight_cools_down_briefly():
    metadata = {"limit_source": "openrouter_in_flight_budget"}
    error = await failure(refused(402, {"retry-after": "3"}, metadata=metadata))
    assert (error.kind, error.retry_after_s) == (ErrorKind.RATE_LIMITED, 3)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        ({"code": 502, "message": "Provider disconnected"}, ErrorKind.SERVER_ERROR),
        ({"code": 429, "message": "slow down"}, ErrorKind.RATE_LIMITED),
    ],
)
async def test_an_error_inside_the_stream_is_never_a_finished_answer(error, kind):
    top_level = Upstream(sse(chunk("par"), chunk("", "error", error=error)))
    assert (await failure(top_level)).kind is kind
    on_choice = chunk("", "error")
    on_choice["choices"][0]["error"] = error
    assert (await failure(Upstream(sse(chunk("par"), on_choice)))).kind is kind


async def test_the_key_is_never_repeated():
    error = await failure(refused(400, message=f"bad {SECRET} sk-or-v1-abcdef123456"))
    assert SECRET not in str(error) and "abcdef" not in str(error)


def test_estimates_use_the_vendors_prices():
    usage = Usage(10_000, 10_000)
    for routed, provider, model in [
        ("openai/gpt-6-luna", "openai", "gpt-6-luna"),
        ("anthropic/claude-haiku-5.5", "anthropic", "claude-haiku-5-5"),
    ]:
        assert estimate_cost("openrouter", routed, usage) == estimate_cost(provider, model, usage)
    assert estimate_cost("openrouter-2", "z-ai/glm-5.3:free", usage) == 0
    assert estimate_cost("openrouter", "someone/unknown", usage) > 0


async def test_the_gateway_records_the_reported_charge():
    adapter = make_adapter("openrouter", Upstream(ANSWER))
    completion = await make_gateway(adapter).complete(ask(), CallContext())
    assert completion.cost_usd == 0.0042
