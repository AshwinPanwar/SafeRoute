"""Anthropic Messages API.

Docs checked 2026-12-31: https://platform.claude.com/docs/en/build-with-claude/streaming,
https://platform.claude.com/docs/en/api/errors
"""

import re
from itertools import takewhile
from typing import Any, Literal

import httpx

from app.gateway.providers._http import (
    HttpAdapter,
    HttpCall,
    StreamDecoder,
    decode_json,
    error_object,
    parse_arguments,
)
from app.gateway.providers._sse import SSEvent
from app.gateway.providers._stop import StopFilter
from app.gateway.types import (
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderChunk,
    ProviderError,
    ToolCallDelta,
    Usage,
)

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
# The API requires a limit. Thinking counts towards it, so a small one can leave no visible text.
DEFAULT_MAX_TOKENS = 16_000

# Models from before adaptive thinking, which reject `thinking: {"type": "adaptive"}`.
_LEGACY = re.compile(r"claude-(?:3|(?:haiku|sonnet|opus)-4(?:-[0-5])?(?:-\d{8})?$)")
# Models that answer 400 to a forced tool call.
_NO_FORCED_TOOLS = re.compile(r"claude-(?:(?:opus|sonnet)-5-[56]|(?:fable|mythos)-5-[12])")
# Models that accept `role: "system"` inside `messages`. The others get later instructions as user
# text. https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
_SYSTEM_TURNS = re.compile(
    r"claude-(?:(?:fable|mythos)-5|opus-(?:5|4-8)|sonnet-5-[56]|haiku-5-5)(?:-|$)"
)
# A limit the account's owner set. It has no error code, only this documented wording.
_OWN_SPEND_LIMIT = re.compile(r"You have reached your specified (?:workspace )?API usage limits")

_FINISH: dict[str, Literal["stop", "length", "tool_calls", "content_filter"]] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

# In-stream errors arrive after a 200, so only their type says what went wrong.
_KIND_BY_TYPE = {
    "invalid_request_error": ErrorKind.BAD_REQUEST,
    "authentication_error": ErrorKind.AUTH,
    "permission_error": ErrorKind.AUTH,
    "not_found_error": ErrorKind.AUTH,
    "request_too_large": ErrorKind.CONTEXT_LENGTH,
    "rate_limit_error": ErrorKind.RATE_LIMITED,
    "api_error": ErrorKind.SERVER_ERROR,
    "timeout_error": ErrorKind.SERVER_ERROR,
    "overloaded_error": ErrorKind.SERVER_ERROR,
}


class AnthropicAdapter(HttpAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        api_key: str,
        timeout: httpx.Timeout,
        name: str = "anthropic",
    ) -> None:
        self._legacy = bool(_LEGACY.match(model))
        super().__init__(
            client,
            name=name,
            model=model,
            context_window=200_000 if self._legacy else 1_000_000,
            api_key=api_key,
            timeout=timeout,
        )

    def _build(self, request: ChatRequest) -> HttpCall:
        # Only the opening instructions go in `system`. It precedes the whole conversation, so
        # adding to it later would invalidate every signed thinking block sent back below.
        opening = list(takewhile(lambda m: m.role == "system", request.messages))
        system = "\n\n".join(m.content for m in opening if m.content)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "messages": self._messages(request.messages[len(opening) :], request.replay_reasoning),
            "stream": True,
        }
        # `temperature` is never sent: this API version rejects it for every model.
        if system:
            body["system"] = system
        if not self._legacy:
            # By default thinking streams as silence. Summaries make it visible to the watchdog;
            # the text itself is never forwarded.
            body["thinking"] = {"type": "adaptive", "display": "summarized"}
        # The API rejects stop sequences that are only whitespace; the decoder applies those.
        if stop := [s for s in request.stop if s.strip()]:
            body["stop_sequences"] = stop
        if request.tools:
            body["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                    # Otherwise large arguments are buffered upstream, which looks like a stall.
                    "eager_input_streaming": True,
                }
                for tool in request.tools
            ]
            body["tool_choice"] = {"type": self._tool_choice(request.tool_choice)}
            if not request.parallel_tool_calls and request.tool_choice != "none":
                body["tool_choice"]["disable_parallel_tool_use"] = True
        headers = {"x-api-key": self._api_key or "", "anthropic-version": API_VERSION}
        return HttpCall(API_URL, headers, body)

    def _tool_choice(self, choice: str) -> str:
        if choice != "required":
            return choice
        # Best effort on models without forced calls; the caller still sees whether one was made.
        return "auto" if _NO_FORCED_TOOLS.match(self.model) else "any"

    def _messages(self, messages: list[ChatMessage], replay: bool) -> list[dict[str, Any]]:
        turns: list[dict[str, Any]] = []
        instructions: list[dict[str, Any]] = []

        def add(role: str, blocks: list[dict[str, Any]]) -> None:
            # All results of a parallel call must share the user turn right after the calls.
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"].extend(blocks)
            else:
                turns.append({"role": role, "content": blocks})

        def add_instructions() -> None:
            """A system turn is only allowed between a user turn and the next assistant turn."""
            if not instructions:
                return
            allowed = _SYSTEM_TURNS.match(self.model) and turns and turns[-1]["role"] == "user"
            add("system" if allowed else "user", instructions[:])
            instructions.clear()

        for message in messages:
            blocks = self._blocks(message, replay)
            if not blocks:
                continue
            if message.role == "system":
                instructions.extend(blocks)
            elif message.role == "assistant":
                add_instructions()
                add("assistant", blocks)
            else:
                add("user", blocks)
        add_instructions()
        return turns

    def _blocks(self, message: ChatMessage, replay: bool) -> list[dict[str, Any]]:
        text = message.content or ""
        if message.role == "tool":
            return [
                {
                    "type": "tool_result",
                    "tool_use_id": _tool_id(message.tool_call_id or ""),
                    "content": text,
                }
            ]
        blocks: list[dict[str, Any]] = []
        written = 0

        def write_text(until: int) -> None:
            nonlocal written
            # The API rejects blank text blocks.
            if text[written:until].strip():
                blocks.append({"type": "text", "text": text[written:until]})
            written = max(written, until)

        for call in message.tool_calls:
            # Thinking must return unmodified, in its original place among text and calls.
            replayed = call.provider_data.get(self.name, {}) if replay else {}
            for item in replayed.get("thinking", []):
                write_text(item["text_offset"])
                blocks.append(item["block"])
            if call is message.tool_calls[0]:
                write_text(len(text))
            blocks.append(
                {
                    "type": "tool_use",
                    "id": _tool_id(call.id),
                    "name": call.name,
                    "input": parse_arguments(call.arguments),
                }
            )
        write_text(len(text))
        return blocks

    def _decoder(self, request: ChatRequest) -> StreamDecoder:
        return _Decoder(self, request)

    def _refine(self, kind: ErrorKind, error: dict[str, Any]) -> ErrorKind:
        kind = _KIND_BY_TYPE.get(str(error.get("type")), kind)
        # Anthropic documents no error code for an oversized prompt, only this wording. If it
        # changes, the request is reported as a plain bad request.
        if kind is ErrorKind.BAD_REQUEST and "prompt is too long" in str(error.get("message")):
            return ErrorKind.CONTEXT_LENGTH
        return kind

    def _is_billing(self, error: dict[str, Any]) -> bool:
        details = error.get("details")
        code = details.get("error_code") if isinstance(details, dict) else None
        return (
            error.get("type") == "billing_error"
            or str(code).endswith("spend_limit_reached")
            # Sent as a 400, which would otherwise look like the caller's mistake.
            or bool(_OWN_SPEND_LIMIT.match(str(error.get("message"))))
        )


def _tool_id(call_id: str) -> str:
    """Anthropic accepts only [a-zA-Z0-9_-] in IDs; other providers are less strict."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", call_id)


class _Decoder(StreamDecoder):
    def __init__(self, adapter: AnthropicAdapter, request: ChatRequest) -> None:
        self._adapter = adapter
        self._return_thinking = request.replay_reasoning
        self._stop_filter = StopFilter([s for s in request.stop if not s.strip()])
        self._usage: dict[str, int] = {}
        self._block: dict[str, Any] = {}
        self._tool_index = -1
        self._tool_has_input = False
        self._text_length = 0
        self._thinking: list[dict[str, Any]] = []  # finished blocks awaiting their tool call

    def feed(self, event: SSEvent) -> list[ProviderChunk]:
        payload = decode_json(self._adapter.name, event.data)
        match payload.get("type"):
            case "message_start":
                return self._report_usage(payload["message"].get("usage"))
            case "content_block_start":
                return self._start(payload["content_block"])
            case "content_block_delta":
                return self._delta(payload["delta"])
            case "content_block_stop":
                return self._stop()
            case "message_delta":
                return self._message_delta(payload)
            case "message_stop":
                self.done = True
            case "error":
                raise self._adapter._error(error_object(payload), None)
        # `ping` and event types added later carry no content.
        return []

    def _start(self, block: dict[str, Any]) -> list[ProviderChunk]:
        self._block = dict(block)
        match block["type"]:
            case "text":
                return self._text(block.get("text", ""))
            case "thinking" | "redacted_thinking":
                return [ProviderChunk(reasoning=True)]
            case "tool_use" if not self._stop_filter.hit:
                self._tool_index += 1
                self._tool_has_input = False
                delta = ToolCallDelta(self._tool_index, id=block["id"], name=block["name"])
                if self._thinking and self._return_thinking:
                    delta.provider_data = {self._adapter.name: {"thinking": self._thinking}}
                    self._thinking = []
                return [ProviderChunk(tool_calls=[delta])]
        return []

    def _delta(self, delta: dict[str, Any]) -> list[ProviderChunk]:
        match delta["type"]:
            case "text_delta":
                return self._text(delta["text"])
            case "thinking_delta":
                self._block["thinking"] = self._block.get("thinking", "") + delta["thinking"]
                return [ProviderChunk(reasoning=True, reasoning_chars=len(delta["thinking"]))]
            case "signature_delta":
                self._block["signature"] = delta["signature"]
                return [ProviderChunk(reasoning=True)]
            case "input_json_delta" if delta["partial_json"] and not self._stop_filter.hit:
                self._tool_has_input = True
                return self._arguments(delta["partial_json"])
        return []

    def _stop(self) -> list[ProviderChunk]:
        kind = self._block.get("type")
        if kind in ("thinking", "redacted_thinking"):
            self._thinking.append({"block": self._block, "text_offset": self._text_length})
        if kind == "tool_use" and not self._tool_has_input and not self._stop_filter.hit:
            return self._arguments("{}")
        return []

    def _message_delta(self, payload: dict[str, Any]) -> list[ProviderChunk]:
        chunks = self._report_usage(payload.get("usage"))
        if reason := payload["delta"].get("stop_reason"):
            if reason == "schema_enforcement_failed":
                raise ProviderError(
                    ErrorKind.SERVER_ERROR, f"{self._adapter.name}: output did not match the schema"
                )
            self.finished = True
            if rest := self._stop_filter.flush():
                chunks.append(ProviderChunk(text=rest))
            finish = "stop" if self._stop_filter.hit else _FINISH.get(reason, "stop")
            chunks.append(ProviderChunk(finish_reason=finish))
        return chunks

    def _text(self, text: str) -> list[ProviderChunk]:
        self._text_length += len(text)
        if not text:
            return []
        visible = self._stop_filter.feed(text)
        # Text held back by the stop filter still proves the provider is alive.
        return [ProviderChunk(text=visible, reasoning=not visible)]

    def _arguments(self, fragment: str) -> list[ProviderChunk]:
        return [ProviderChunk(tool_calls=[ToolCallDelta(self._tool_index, arguments=fragment)])]

    def _report_usage(self, usage: dict[str, Any] | None) -> list[ProviderChunk]:
        if not usage:
            return []
        self._usage.update({k: v for k, v in usage.items() if isinstance(v, int)})
        # Unlike OpenAI and Gemini, `input_tokens` leaves out cached tokens.
        tokens_in = sum(
            self._usage.get(key, 0)
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        return [ProviderChunk(usage=Usage(tokens_in, self._usage.get("output_tokens", 0)))]
