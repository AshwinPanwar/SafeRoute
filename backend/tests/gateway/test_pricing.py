import pytest

from app.gateway.pricing import UNKNOWN_MODEL, estimate_cost, estimate_input_tokens
from app.gateway.types import ChatMessage, ChatRequest, ToolSpec, Usage

MILLION = Usage(1_000_000, 1_000_000)


@pytest.mark.parametrize(
    ("provider", "model", "usage", "expected"),
    [
        ("openai", "gpt-4o", MILLION, 12.50),
        ("openai", "gpt-4o-2024-08-06", MILLION, 12.50),
        ("openai", "gpt-4o-mini", MILLION, 0.75),
        ("anthropic", "claude-haiku-4-5-20251001", MILLION, 6.00),
        ("anthropic", "claude-haiku-5-5", Usage(100_000, 0), 0.01),
        ("anthropic", "claude-haiku-5-5", Usage(200_000, 0), 0.10),
        ("mock-primary", "simulated-primary", MILLION, 0),
        ("local", "anything", MILLION, 0),
    ],
)
def test_known_prices(provider, model, usage, expected):
    assert estimate_cost(provider, model, usage) == pytest.approx(expected)


@pytest.mark.parametrize("model", ["gpt-4o-ultra", "gpt-99", "claude-opus-5-6"])
def test_unlisted_models_get_the_high_default_not_a_relatives_price(model):
    expected = UNKNOWN_MODEL.input + UNKNOWN_MODEL.output
    assert estimate_cost("openai", model, MILLION) == expected


def test_input_estimate_counts_messages_and_tools():
    plain = ChatRequest(messages=[ChatMessage(role="user", content="x" * 400)])
    assert estimate_input_tokens(plain) == 104
    with_tool = plain.model_copy(update={"tools": [ToolSpec(name="t", description="d" * 400)]})
    assert estimate_input_tokens(with_tool) > 200
