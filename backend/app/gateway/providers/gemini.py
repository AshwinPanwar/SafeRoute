"""Google Gemini `streamGenerateContent`.

Google now recommends its Interactions API for new work. `generateContent` stays supported, and
its stateless, full-history requests are what a gateway that may switch provider needs.

Docs checked 2026-12-31: https://aistudio.google.com/api-reference/generate-content,
https://aistudio.google.com/docs/thought-signatures?generate-content=true
"""

import json
import re
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

import httpx

from app import strict_json
from app.gateway.providers._http import (
    HttpAdapter,
    HttpCall,
    StreamDecoder,
    decode_json,
    error_object,
    parse_arguments,
)
from app.gateway.providers._sse import SSEvent
from app.gateway.types import (
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderChunk,
    ProviderError,
    ToolCallDelta,
    Usage,
)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
CONTEXT_WINDOW = 1_048_576

# Gemini 3 and later reject a function call without a signature. This documented placeholder
# admits calls that another provider's model made.
FOREIGN_CALL_SIGNATURE = "skip_thought_signature_validator"

_TOOL_MODES = {"auto": "AUTO", "none": "NONE", "required": "ANY"}

_FINISH: dict[str, Literal["stop", "length", "content_filter"]] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "CONTINUATION": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "LANGUAGE": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "ESCALATION": "content_filter",
}

_KIND_BY_STATUS = {
    "INVALID_ARGUMENT": ErrorKind.BAD_REQUEST,
    # Documented for accounts whose region requires billing to be enabled.
    "FAILED_PRECONDITION": ErrorKind.AUTH,
    "UNAUTHENTICATED": ErrorKind.AUTH,
    "PERMISSION_DENIED": ErrorKind.AUTH,
    "NOT_FOUND": ErrorKind.AUTH,
    "RESOURCE_EXHAUSTED": ErrorKind.RATE_LIMITED,
}


class GeminiAdapter(HttpAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        api_key: str,
        timeout: httpx.Timeout,
        name: str = "gemini",
    ) -> None:
        super().__init__(
            client,
            name=name,
            model=model,
            context_window=CONTEXT_WINDOW,
            api_key=api_key,
            timeout=timeout,
        )

    def _build(self, request: ChatRequest) -> HttpCall:
        # Thought summaries show the watchdog that a silent model is working. They are never
        # forwarded. `temperature` is left out: current models ignore it and future ones reject it.
        generation: dict[str, Any] = {"thinkingConfig": {"includeThoughts": True}}
        if request.max_tokens is not None:
            generation["maxOutputTokens"] = request.max_tokens
        if request.stop:
            generation["stopSequences"] = request.stop
        body: dict[str, Any] = {
            "contents": self._contents(request.messages),
            "generationConfig": generation,
        }
        system = [{"text": m.content} for m in request.messages if m.role == "system" and m.content]
        if system:
            body["systemInstruction"] = {"parts": system}
        if request.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parametersJsonSchema": tool.parameters,
                        }
                        for tool in request.tools
                    ]
                }
            ]
            body["toolConfig"] = {
                "functionCallingConfig": {"mode": _TOOL_MODES[request.tool_choice]}
            }
        url = f"{BASE_URL}/models/{quote(self.model, safe='')}:streamGenerateContent?alt=sse"
        # The key goes in a header, never in the URL, where proxies and logs would record it.
        return HttpCall(url, {"x-goog-api-key": self._api_key or ""}, body)

    def _contents(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        call_names: dict[str, str] = {}
        for message in messages:
            if message.role == "system":
                continue
            call_names.update({call.id: call.name for call in message.tool_calls})
            if message.role == "tool":
                call_id = message.tool_call_id or ""
                parts = [_function_response(message, call_names.get(call_id, message.name or ""))]
            else:
                parts = self._parts(message)
            if not parts:
                continue
            role = "model" if message.role == "assistant" else "user"
            # Parallel results must follow all their calls together, not interleaved with them.
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        for content in contents:
            first_call = next((p for p in content["parts"] if "functionCall" in p), None)
            if first_call:
                first_call.setdefault("thoughtSignature", FOREIGN_CALL_SIGNATURE)
        return contents

    def _parts(self, message: ChatMessage) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"text": message.content}] if message.content else []
        for call in message.tool_calls:
            part: dict[str, Any] = {
                "functionCall": {
                    "id": call.id,
                    "name": call.name,
                    "args": parse_arguments(call.arguments),
                }
            }
            if signature := call.provider_data.get(self.name, {}).get("thought_signature"):
                part["thoughtSignature"] = signature
            parts.append(part)
        return parts

    def _decoder(self, request: ChatRequest) -> StreamDecoder:
        return _Decoder(self)

    def _refine(self, kind: ErrorKind, error: dict[str, Any]) -> ErrorKind:
        details = error.get("details")
        reasons = {d.get("reason") for d in details or [] if isinstance(d, dict)}
        # Google reports a bad key as 400 INVALID_ARGUMENT, which would otherwise look like the
        # caller's mistake and end the request instead of failing over.
        if any(str(reason).startswith("API_KEY_") for reason in reasons):
            return ErrorKind.AUTH
        kind = _KIND_BY_STATUS.get(str(error.get("status")), kind)
        message = str(error.get("message", "")).lower()
        if kind is ErrorKind.BAD_REQUEST and re.search(r"token count.*exceeds", message):
            return ErrorKind.CONTEXT_LENGTH
        return kind


def _function_response(message: ChatMessage, name: str) -> dict[str, Any]:
    try:
        response = strict_json.loads(message.content or "")
    except ValueError:
        response = message.content or ""
    if not isinstance(response, dict):
        response = {"result": response}
    return {"functionResponse": {"id": message.tool_call_id, "name": name, "response": response}}


class _Decoder(StreamDecoder):
    def __init__(self, adapter: GeminiAdapter) -> None:
        self._adapter = adapter
        self._tool_count = 0

    def feed(self, event: SSEvent) -> list[ProviderChunk]:
        payload = decode_json(self._adapter.name, event.data)
        if payload.get("error"):
            raise self._adapter._error(error_object(payload), None)

        chunks: list[ProviderChunk] = []
        candidate = (payload.get("candidates") or [{}])[0]
        for part in (candidate.get("content") or {}).get("parts") or []:
            chunks.extend(self._part(part))
        if usage := payload.get("usageMetadata"):
            chunks.append(ProviderChunk(usage=_usage(usage)))
        if reason := candidate.get("finishReason"):
            chunks.append(ProviderChunk(finish_reason=self._finish(reason)))
        elif (payload.get("promptFeedback") or {}).get("blockReason"):
            # A blocked prompt returns no candidate at all.
            self.finished = True
            chunks.append(ProviderChunk(finish_reason="content_filter"))
        return chunks

    def _part(self, part: dict[str, Any]) -> list[ProviderChunk]:
        if call := part.get("functionCall"):
            delta = ToolCallDelta(
                index=self._tool_count,
                id=call.get("id") or f"call_{uuid4().hex}",
                name=call["name"],
                arguments=json.dumps(call.get("args") or {}, ensure_ascii=False),
            )
            if signature := part.get("thoughtSignature"):
                delta.provider_data = {self._adapter.name: {"thought_signature": signature}}
            self._tool_count += 1
            return [ProviderChunk(tool_calls=[delta])]
        if part.get("thought"):
            return [ProviderChunk(reasoning=True, reasoning_chars=len(part.get("text") or ""))]
        return [ProviderChunk(text=part["text"])] if part.get("text") else []

    def _finish(self, reason: str) -> Literal["stop", "length", "tool_calls", "content_filter"]:
        finish = _FINISH.get(reason)
        if finish is None:
            # Such as MALFORMED_FUNCTION_CALL: no usable answer, but another provider may succeed.
            raise ProviderError(
                ErrorKind.SERVER_ERROR, f"{self._adapter.name}: generation failed ({reason})"
            )
        self.finished = True
        return "tool_calls" if finish == "stop" and self._tool_count else finish


def _usage(usage: dict[str, Any]) -> Usage:
    """Thinking is billed as output but reported separately. Prompt tokens include cache hits."""

    def total(*keys: str) -> int:
        return sum(usage.get(key) or 0 for key in keys)

    return Usage(
        tokens_in=total("promptTokenCount", "toolUsePromptTokenCount"),
        tokens_out=total("candidatesTokenCount", "thoughtsTokenCount"),
    )
