"""Shared gateway contracts. Adapters, the router, the agent and the API all depend on these."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str  # JSON text, exactly as the model produced it
    # Opaque data a provider needs back on the next turn, keyed by provider name.
    # Other providers ignore it.
    provider_data: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ToolSpec(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ChatRequest(BaseModel):
    """Provider-neutral request. The HTTP layer converts to and from the OpenAI wire format."""

    messages: list[ChatMessage]
    # None or "auto" uses the configured order. A provider name or model name is tried first.
    model: str | None = None
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: Literal["auto", "none", "required"] = "auto"
    temperature: float | None = None
    max_tokens: int | None = None
    stop: list[str] = Field(default_factory=list)
    parallel_tool_calls: bool = True
    # False when the caller's history leaves out something the model saw, such as retrieved
    # passages, or when the tools differ from turn to turn. Signed reasoning is only valid after
    # exactly the text it followed, so it is then neither sent back nor returned.
    replay_reasoning: bool = True


class ErrorKind(StrEnum):
    BAD_REQUEST = "bad_request"
    CONTEXT_LENGTH = "context_length"
    AUTH = "auth"
    RATE_LIMITED = "rate_limited"
    SERVER_ERROR = "server_error"
    CONNECTION = "connection"
    WATCHDOG_TIMEOUT = "watchdog_timeout"
    DEADLINE = "deadline"


class SkipReason(StrEnum):
    CIRCUIT_OPEN = "circuit_open"
    MISCONFIGURED = "misconfigured"
    COOLDOWN = "cooldown"
    RATE_BUDGET = "rate_budget"
    CONTEXT_TOO_SMALL = "context_too_small"
    TOOLS_UNSUPPORTED = "tools_unsupported"


class ProviderError(Exception):
    """The only exception type an adapter may raise for an upstream failure."""

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.retry_after_s = retry_after_s


@dataclass(slots=True)
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None  # the actual charge, from providers that report one


@dataclass(slots=True)
class ToolCallDelta:
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""
    provider_data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProviderChunk:
    """One normalised upstream event. Unset fields mean "nothing of this kind".

    `reasoning` marks hidden model thinking: it proves progress and resets the watchdog, but is
    never forwarded. `reasoning_chars` is its visible length, which stands in for its cost if the
    provider never reports usage. A chunk with every field unset is a keep-alive and must not
    reset the watchdog.
    """

    text: str = ""
    tool_calls: list[ToolCallDelta] = field(default_factory=list)
    reasoning: bool = False
    reasoning_chars: int = 0
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] | None = None
    usage: Usage | None = None  # cumulative totals; the last value wins


@dataclass(slots=True)
class CallContext:
    request_id: UUID = field(default_factory=uuid4)
    user_id: UUID | None = None
    run_id: UUID | None = None
    # True when the caller understands `stream_reset`, so mid-stream failover is allowed.
    allow_reset: bool = False


class ProviderAdapter(Protocol):
    """Translates one provider. Contains no retry, routing, timeout or logging logic."""

    name: str
    model: str
    context_window: int
    # Optional: `supports_tools = False` skips the provider for requests that offer tools.

    def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[ProviderChunk]:
        """Yield chunks, or raise ProviderError. Closing the iterator must cancel the call.

        A stream that ends without a finish reason is a dropped connection and must raise
        ProviderError(CONNECTION), never look like success.
        """
        ...

    async def aclose(self) -> None: ...


# ---- Events the gateway yields to its callers ----


@dataclass(slots=True)
class StatusEvent:
    """`type` is one of: trying_provider, watchdog_timeout, switching_provider, stream_reset,
    streaming, done, failed. `data` is JSON-serialisable and is sent to opted-in clients."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TextDelta:
    text: str


@dataclass(slots=True)
class Completion:
    """The final event of a successful stream, and the result of `Gateway.complete`."""

    request_id: UUID
    provider: str
    model: str
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str
    usage: Usage  # of the successful attempt
    cost_usd: float  # of all attempts
    total_tokens: int  # of all attempts


GatewayEvent = StatusEvent | TextDelta | ToolCallDelta | Completion


class GatewayError(Exception):
    """Every option was exhausted, or the request itself is invalid."""

    def __init__(
        self, kind: str, message: str, *, status: int, attempts: list[dict[str, Any]] | None = None
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.attempts = attempts or []


class Gateway(Protocol):
    def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[GatewayEvent]:
        """Yield events ending in one Completion, or raise GatewayError.

        On `stream_reset` the caller must discard all text and tool-call deltas received so far.
        """
        ...

    async def complete(self, request: ChatRequest, ctx: CallContext) -> Completion: ...
