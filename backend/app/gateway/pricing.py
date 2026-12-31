"""Versioned price table and token estimates.

Costs are estimates. The table holds public list prices for standard, uncached, text-only calls,
so prompt caching, batch discounts and partner platforms are not reflected.
"""

import json
import re
from dataclasses import dataclass

from app.gateway.types import ChatRequest, Usage

PRICES_VERSION = "2026-12-31"

FREE_PROVIDERS = frozenset({"local", "mock-primary", "mock-backup"})


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million tokens. Long prompts cost more on some models."""

    input: float
    output: float
    long_from: int | None = None  # prompts above this many tokens use the long prices
    long_input: float = 0.0
    long_output: float = 0.0


def _openai_long(input: float, output: float) -> Price:
    return Price(input, output, 272_000, input * 2, output * 1.5)


PRICES: dict[str, dict[str, Price]] = {
    "openai": {
        "gpt-6.3-astra": _openai_long(8, 40),
        "gpt-6.2-astra": _openai_long(8, 40),
        "gpt-6-astra": _openai_long(10, 50),
        "gpt-6.2-sol": _openai_long(2, 10),
        "gpt-6.1-sol": _openai_long(2, 10),
        "gpt-6-sol": _openai_long(2, 10),
        "gpt-6.1-terra": _openai_long(1, 5),
        "gpt-6-luna": _openai_long(0.10, 0.50),
        "gpt-5.6-sol": _openai_long(5, 30),
        "gpt-5.6-terra": _openai_long(2, 12),
        "gpt-5.6-luna": _openai_long(0.20, 1.20),
        "gpt-5.5": _openai_long(5, 30),
        "gpt-5.4": _openai_long(2.50, 15),
        "gpt-5.4-mini": Price(0.75, 4.50),
        "gpt-5.4-nano": Price(0.20, 1.25),
        "gpt-5.2": Price(1.75, 14),
        "gpt-5.1": Price(1.25, 10),
        "gpt-4.1": Price(2, 8),
        "gpt-4.1-mini": Price(0.40, 1.60),
        "gpt-4o": Price(2.50, 10),
        "gpt-4o-mini": Price(0.15, 0.60),
    },
    "anthropic": {
        "claude-fable-5-2": Price(8, 40),
        "claude-fable-5-1": Price(10, 50),
        "claude-fable-5": Price(10, 50),
        "claude-opus-5-6": Price(4, 20),
        "claude-opus-5-5": Price(4, 20),
        "claude-opus-5": Price(5, 25),
        "claude-opus-4-8": Price(5, 25),
        "claude-opus-4-7": Price(5, 25),
        "claude-opus-4-6": Price(5, 25),
        "claude-sonnet-5-6": Price(2, 10),
        "claude-sonnet-5-5": Price(2, 10),
        "claude-sonnet-5": Price(2, 10),
        "claude-sonnet-4-6": Price(3, 15),
        "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
        "claude-haiku-4-5": Price(1, 5),
    },
    "gemini": {
        "gemini-4-carbon": Price(4, 20),
        "gemini-4-neon": Price(3, 15),
        "gemini-4-hydrogen": Price(1.50, 7.50),
        "gemini-helium": Price(1.50, 7.50),
        # Prices from 1 January 2027. An introductory discount ends the day before.
        "gemini-3.8-flash": Price(1.50, 7.50),
        "gemini-3.6-flash": Price(1.50, 7.50),
        "gemini-3.5-flash-lite": Price(0.30, 2.50),
        "gemini-3.1-pro-preview": Price(2, 12, 200_000, 4, 18),
        "gemini-3.1-flash-lite": Price(0.25, 1.50),
        "gemini-3-flash-preview": Price(0.50, 3),
        "gemini-2.5-flash-lite": Price(0.10, 0.40),
    },
}

# Deliberately high, so an unlisted model uses up the daily spend cap early rather than never.
UNKNOWN_MODEL = Price(15, 75)

# A dated snapshot costs the same as its base model. A different version number does not:
# "gpt-5.4-mini" must never be priced as "gpt-5.4".
_SNAPSHOT_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|latest)$")


def estimate_cost(provider: str, model: str, usage: Usage) -> float:
    if provider in FREE_PROVIDERS:
        return 0.0
    if "/" in model:  # an OpenRouter model, such as `anthropic/claude-haiku-5.5` or `x/y:free`
        if model.endswith(":free"):
            return 0.0
        provider, model = model.split("/", 1)
        if provider == "anthropic":
            model = model.replace(".", "-")
    table = PRICES.get(provider, {})
    price = table.get(model) or table.get(_SNAPSHOT_SUFFIX.sub("", model)) or UNKNOWN_MODEL
    input_price, output_price = price.input, price.output
    if price.long_from is not None and usage.tokens_in > price.long_from:
        input_price, output_price = price.long_input, price.long_output
    return (usage.tokens_in * input_price + usage.tokens_out * output_price) / 1_000_000


# ---- Token estimates ----

# Used to reserve budget before a call and when a stream dies before reporting usage. About four
# characters per token holds for English on common tokenizers; code and other scripts run higher.
CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4
DEFAULT_OUTPUT_TOKENS = 1024


def text_tokens(characters: int) -> int:
    return -(-characters // CHARS_PER_TOKEN)


def estimate_input_tokens(request: ChatRequest) -> int:
    characters = sum(
        len(m.content or "") + sum(len(c.name) + len(c.arguments) for c in m.tool_calls)
        for m in request.messages
    )
    characters += sum(
        len(t.name) + len(t.description) + len(json.dumps(t.parameters)) for t in request.tools
    )
    return text_tokens(characters) + MESSAGE_OVERHEAD_TOKENS * len(request.messages)


def estimate_total_tokens(request: ChatRequest) -> int:
    return estimate_input_tokens(request) + (request.max_tokens or DEFAULT_OUTPUT_TOKENS)
