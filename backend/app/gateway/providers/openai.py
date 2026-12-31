"""OpenAI Chat Completions, also used for any OpenAI-compatible server (vLLM, Ollama).

API reference checked 2026-12-31:
https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
"""

import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from app.gateway.providers._http import (
    HttpAdapter,
    HttpCall,
    StreamDecoder,
    decode_json,
    error_object,
)
from app.gateway.providers._sse import SSEvent
from app.gateway.providers._stop import StopFilter
from app.gateway.types import (
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderChunk,
    ToolCallDelta,
    Usage,
)

OPENAI_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    context_window: int
    # Reasoning models reject `stop` and custom temperatures, and expect `developer` messages.
    reasoning: bool = True
    # Chat Completions streams nothing while a model reasons, which the watchdog cannot tell from
    # a stall. Each model therefore gets the lowest effort it accepts. `none` is also the only
    # effort at which the first GPT-6 models support function calling on this endpoint.
    effort: str | None = None
    # Two of those reject `none`, so they cannot call functions on this endpoint at all.
    tools: bool = True


# Every OpenAI model in the price table. Exact names, because a "-pro" or "-codex" variant accepts
# different efforts from the model it is named after.
_PROFILES = {
    "gpt-6.3-astra": ModelProfile(1_050_000, effort="low"),
    "gpt-6.2-astra": ModelProfile(1_050_000, effort="low"),
    "gpt-6-astra": ModelProfile(1_050_000, effort="low", tools=False),
    "gpt-6.2-sol": ModelProfile(1_050_000, effort="low"),
    "gpt-6.1-sol": ModelProfile(1_050_000, effort="low", tools=False),
    "gpt-6-sol": ModelProfile(1_050_000, effort="none"),
    "gpt-6.1-terra": ModelProfile(1_050_000, effort="none"),
    "gpt-6-luna": ModelProfile(1_050_000, effort="none"),
    "gpt-5.6-sol": ModelProfile(1_050_000, effort="none"),
    "gpt-5.6-terra": ModelProfile(1_050_000, effort="none"),
    "gpt-5.6-luna": ModelProfile(1_050_000, effort="none"),
    "gpt-5.5": ModelProfile(1_050_000, effort="none"),
    "gpt-5.4": ModelProfile(1_050_000, effort="none"),
    "gpt-5.4-mini": ModelProfile(400_000, effort="none"),
    "gpt-5.4-nano": ModelProfile(400_000, effort="none"),
    "gpt-5.2": ModelProfile(400_000, effort="none"),
    "gpt-5.1": ModelProfile(400_000, effort="none"),
    "gpt-4.1": ModelProfile(1_047_576, reasoning=False),
    "gpt-4.1-mini": ModelProfile(1_047_576, reasoning=False),
    "gpt-4o": ModelProfile(128_000, reasoning=False),
    "gpt-4o-mini": ModelProfile(128_000, reasoning=False),
}
_UNKNOWN_OPENAI = ModelProfile(128_000)
# A dated snapshot, or an OpenRouter variant such as ":batch".
_SUFFIX = re.compile(r"(?:-\d{4}-\d{2}-\d{2}|-latest)?(?::[\w-]+)?$")
# A local server's window depends on how it was launched. Override with `context_window`.
_LOCAL = ModelProfile(32_768, reasoning=False)

_FINISH: dict[str, Literal["stop", "length", "tool_calls", "content_filter"]] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}

_BILLING_CODES = {
    "insufficient_quota",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
}


def profile_for(model: str) -> ModelProfile:
    return _PROFILES.get(_SUFFIX.sub("", model), _UNKNOWN_OPENAI)


def has_profile(model: str) -> bool:
    return profile_for(model) is not _UNKNOWN_OPENAI


class OpenAIAdapter(HttpAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        api_key: str | None,
        timeout: httpx.Timeout,
        name: str = "openai",
        base_url: str = OPENAI_BASE_URL,
        context_window: int | None = None,
    ) -> None:
        self._local = name != "openai"
        self._profile = _LOCAL if self._local else profile_for(model)
        self.supports_tools = self._profile.tools
        self._url = base_url.rstrip("/") + "/chat/completions"
        super().__init__(
            client,
            name=name,
            model=model,
            context_window=context_window or self._profile.context_window,
            api_key=api_key,
            timeout=timeout,
        )

    def _build(self, request: ChatRequest) -> HttpCall:
        profile = self._profile
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [_message(m, developer=profile.reasoning) for m in request.messages],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.max_tokens is not None:
            # OpenAI deprecated `max_tokens`; compatible servers may know nothing else.
            body["max_tokens" if self._local else "max_completion_tokens"] = request.max_tokens
        if profile.effort:
            body["reasoning_effort"] = profile.effort
        if not profile.reasoning:
            if request.temperature is not None:
                body["temperature"] = request.temperature
            if request.stop:
                body["stop"] = request.stop
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
            body["tool_choice"] = request.tool_choice
            if not request.parallel_tool_calls:
                body["parallel_tool_calls"] = False
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        return HttpCall(self._url, headers, body)

    def _decoder(self, request: ChatRequest) -> StreamDecoder:
        return _Decoder(self, request.stop if self._profile.reasoning else [])

    def _refine(self, kind: ErrorKind, error: dict[str, Any]) -> ErrorKind:
        code, type_ = error.get("code"), error.get("type")
        message = str(error.get("message", "")).lower()
        if code == "context_length_exceeded":
            return ErrorKind.CONTEXT_LENGTH
        # vLLM and similar servers report this only in prose.
        if kind is ErrorKind.BAD_REQUEST and "maximum context length" in message:
            return ErrorKind.CONTEXT_LENGTH
        if code in ("model_not_found", "invalid_api_key"):
            return ErrorKind.AUTH
        if code in ("rate_limit_exceeded", "slow_down") or type_ == "rate_limit_error":
            return ErrorKind.RATE_LIMITED
        return kind

    def _is_billing(self, error: dict[str, Any]) -> bool:
        return error.get("code") in _BILLING_CODES or error.get("type") == "insufficient_quota"


def _message(message: ChatMessage, *, developer: bool) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content or "",
        }
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments or "{}"},
                }
                for call in message.tool_calls
            ],
        }
    role = "developer" if developer and message.role == "system" else message.role
    return {"role": role, "content": message.content or ""}


class _Decoder(StreamDecoder):
    def __init__(self, adapter: OpenAIAdapter, stop: list[str]) -> None:
        self._adapter = adapter
        self._stop = StopFilter(stop)
        self._saw_tool_call = False

    def feed(self, event: SSEvent) -> list[ProviderChunk]:
        if event.data.strip() == "[DONE]":
            self.done = True
            return []
        payload = decode_json(self._adapter.name, event.data)
        if payload.get("error"):
            raise self._adapter._error(error_object(payload), None)

        chunks: list[ProviderChunk] = []
        choices = payload.get("choices") or []
        if choices:
            chunks.extend(self._choice(choices[0]))
        if usage := payload.get("usage"):
            # Prompt tokens include cached ones, and completion tokens include reasoning.
            chunks.append(
                ProviderChunk(
                    usage=Usage(
                        usage.get("prompt_tokens") or 0,
                        usage.get("completion_tokens") or 0,
                        usage.get("cost"),  # OpenRouter only
                    )
                )
            )
        return chunks

    def _choice(self, choice: dict[str, Any]) -> list[ProviderChunk]:
        chunks: list[ProviderChunk] = []
        delta = choice.get("delta") or {}
        if text := delta.get("content") or delta.get("refusal"):
            visible = self._stop.feed(text)
            # Text held back by the stop filter still proves the provider is alive.
            chunks.append(ProviderChunk(text=visible, reasoning=not visible))
        # Not part of OpenAI's API: vLLM and Ollama expose hidden thinking under these names.
        if thinking := delta.get("reasoning_content") or delta.get("reasoning"):
            chunks.append(ProviderChunk(reasoning=True, reasoning_chars=len(thinking)))
        if (calls := delta.get("tool_calls")) and not self._stop.hit:
            self._saw_tool_call = True
            chunks.append(
                ProviderChunk(tool_calls=[_tool_delta(i, call) for i, call in enumerate(calls)])
            )
        if reason := choice.get("finish_reason"):
            if reason == "error":  # OpenRouter: generation broke off after a partial answer
                raise self._adapter._error(error_object(choice), None)
            self.finished = True
            if rest := self._stop.flush():
                chunks.append(ProviderChunk(text=rest))
            finish = "stop" if self._stop.hit else _FINISH.get(reason, "stop")
            # Forced calls and some compatible servers report "stop" alongside tool calls.
            if finish == "stop" and self._saw_tool_call:
                finish = "tool_calls"
            chunks.append(ProviderChunk(finish_reason=finish))
        return chunks


def _tool_delta(position: int, call: dict[str, Any]) -> ToolCallDelta:
    function = call.get("function") or {}
    index = call.get("index")
    return ToolCallDelta(
        index=position if index is None else index,
        id=call.get("id") or None,
        name=function.get("name") or None,
        arguments=function.get("arguments") or "",
    )
