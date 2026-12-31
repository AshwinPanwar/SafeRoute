"""What every HTTP adapter shares: one streaming call, error mapping and secret hygiene.

Subclasses only translate: `_build` turns a ChatRequest into an HTTP request, a `StreamDecoder`
turns upstream events into ProviderChunks, and `_refine` recognises provider-specific errors.
"""

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app import strict_json
from app.config import Settings
from app.gateway.providers._sse import SSEParser, SSEvent
from app.gateway.types import CallContext, ChatRequest, ErrorKind, ProviderChunk, ProviderError

# An exhausted balance or spend cap needs a person, but recovers without a config change. A long
# cooldown avoids hammering the provider without disabling it until the next restart.
BILLING_COOLDOWN_S = 900.0

_MAX_MESSAGE_CHARS = 300
_KEY_PATTERN = re.compile(r"\b(?:sk-[\w*-]{6,}|AIza[\w-]{10,})")


@dataclass(slots=True)
class HttpCall:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]


class StreamDecoder(ABC):
    """Per-request state for one upstream stream."""

    finished = False  # a finish reason was seen, so the answer is complete
    done = False  # nothing more will follow; stop reading

    @abstractmethod
    def feed(self, event: SSEvent) -> list[ProviderChunk]: ...


class HttpAdapter(ABC):
    name: str
    model: str
    context_window: int

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        name: str,
        model: str,
        context_window: int,
        api_key: str | None,
        timeout: httpx.Timeout,
    ) -> None:
        self.name = name
        self.model = model
        self.context_window = context_window
        self._client = client
        self._api_key = api_key
        self._timeout = timeout

    @abstractmethod
    def _build(self, request: ChatRequest) -> HttpCall: ...

    @abstractmethod
    def _decoder(self, request: ChatRequest) -> StreamDecoder: ...

    def _refine(self, kind: ErrorKind, error: dict[str, Any]) -> ErrorKind:
        """Correct the kind derived from the HTTP status, using the provider's error object."""
        return kind

    def _is_billing(self, error: dict[str, Any]) -> bool:
        return False

    async def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[ProviderChunk]:
        call, body = self._prepare(request)
        decoder = self._decoder(request)
        parser = SSEParser()
        try:
            # Leaving this block for any reason, including cancellation, closes the connection.
            async with self._client.stream(
                "POST", call.url, headers=call.headers, content=body, timeout=self._timeout
            ) as response:
                if response.status_code != 200:
                    raise self._http_error(response, await response.aread())
                async for data in response.aiter_bytes():
                    for event in parser.feed(data):
                        for chunk in self._decode(decoder, event):
                            yield chunk
                        if decoder.done:
                            return
        except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as exc:
            # Only the trailer was lost if the answer had already finished.
            if not decoder.finished:
                # `from None`: transport exceptions reference the request, whose headers hold keys.
                raise ProviderError(
                    ErrorKind.CONNECTION, f"{self.name}: {type(exc).__name__}"
                ) from None
        if not decoder.finished:
            raise ProviderError(
                ErrorKind.CONNECTION, f"{self.name}: stream ended before the answer was complete"
            )

    def _prepare(self, request: ChatRequest) -> tuple[HttpCall, bytes]:
        """The call and its encoded body.

        Whatever goes wrong here comes from the request, before the provider is contacted, so it
        must not count as a provider failure: a caller could otherwise open every circuit.
        """
        try:
            call = self._build(request)
            body = json.dumps(
                call.body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        except UnicodeEncodeError:
            # Lone surrogates are valid in JSON escapes but cannot be sent as UTF-8.
            raise ProviderError(
                ErrorKind.BAD_REQUEST, "the request contains text that is not valid Unicode"
            ) from None
        except (ValueError, TypeError, LookupError, AttributeError, RecursionError) as exc:
            # `from None`: the exception may quote the prompt, which must not reach the logs.
            raise ProviderError(
                ErrorKind.BAD_REQUEST,
                f"the request contains a value that cannot be sent ({type(exc).__name__})",
            ) from None
        call.headers["Content-Type"] = "application/json"
        return call, body

    def _decode(self, decoder: StreamDecoder, event: SSEvent) -> list[ProviderChunk]:
        try:
            return decoder.feed(event)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ProviderError(
                ErrorKind.SERVER_ERROR, f"{self.name}: unexpected stream event ({exc!r})"[:200]
            ) from exc

    async def aclose(self) -> None:  # noqa: B027
        """The HTTP client is shared and closed by its owner."""

    def _http_error(self, response: httpx.Response, body: bytes) -> ProviderError:
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        return self._error(error_object(payload), response.status_code, response.headers)

    def _error(
        self,
        error: dict[str, Any],
        status: int | None,
        headers: Mapping[str, str] | None = None,
    ) -> ProviderError:
        kind = ErrorKind.SERVER_ERROR if status is None else kind_for_status(status)
        kind = self._refine(kind, error)
        retry_after = parse_retry_after(headers or {})
        if status == 402 or self._is_billing(error):
            kind = ErrorKind.RATE_LIMITED
            retry_after = max(retry_after or 0.0, BILLING_COOLDOWN_S)
        elif kind is ErrorKind.RATE_LIMITED and retry_after is None:
            retry_after = retry_info_delay(error)

        if kind is ErrorKind.AUTH:
            # Authentication errors can echo part of the key, so upstream text is not repeated.
            message = (
                f"model '{self.model}' was not found or is not available to this account"
                if status == 404
                else "credentials were rejected, or the account may not use this API"
            )
        else:
            message = self._clean(str(error.get("message") or f"HTTP {status}"))
        return ProviderError(
            kind, f"{self.name}: {message}", status=status, retry_after_s=retry_after
        )

    def _clean(self, message: str) -> str:
        if self._api_key:
            message = message.replace(self._api_key, "[redacted]")
        return _KEY_PATTERN.sub("[redacted]", message)[:_MAX_MESSAGE_CHARS]


def kind_for_status(status: int) -> ErrorKind:
    if status in (401, 403, 404):
        # A missing model or endpoint is a deployment mistake that every request would hit, so it
        # is treated like a bad key: skip this provider until its configuration changes.
        return ErrorKind.AUTH
    if status in (402, 429):
        return ErrorKind.RATE_LIMITED
    if status == 413:
        return ErrorKind.CONTEXT_LENGTH
    if status >= 500 or status < 400 or status in (408, 409):
        return ErrorKind.SERVER_ERROR
    return ErrorKind.BAD_REQUEST


def error_object(payload: Any) -> dict[str, Any]:
    """The `error` object all three providers use, tolerating servers that send a bare string."""
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return error
    return {"message": error} if isinstance(error, str) else {}


def decode_json(name: str, data: str) -> dict[str, Any]:
    try:
        payload = json.loads(data)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise ProviderError(ErrorKind.SERVER_ERROR, f"{name}: malformed stream event")
    return payload


def parse_retry_after(headers: Mapping[str, str], now: datetime | None = None) -> float | None:
    """Seconds to wait, from `retry-after-ms`, or `retry-after` as seconds or an HTTP date."""
    for header, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        try:
            seconds = float(headers.get(header, "")) / scale
        except ValueError:
            continue
        if 0 <= seconds < float("inf"):
            return seconds
    try:
        when = parsedate_to_datetime(headers.get("retry-after", ""))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


def retry_info_delay(error: dict[str, Any]) -> float | None:
    """Google's `google.rpc.RetryInfo` detail, for example {"retryDelay": "34.5s"}."""
    details = error.get("details")
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None


def parse_arguments(arguments: str) -> dict[str, Any]:
    """Tool arguments as the object Anthropic and Gemini require in history.

    Another model may have produced invalid JSON. Keep it visible rather than fail the request.
    """
    if not arguments.strip():
        return {}
    try:
        parsed = strict_json.loads(arguments)
    except ValueError:
        parsed = None
    return parsed if isinstance(parsed, dict) else {"_invalid_arguments": arguments}


def build_timeout(settings: Settings) -> httpx.Timeout:
    """The gateway's watchdog decides when a stream has stalled. The read timeout is only a
    backstop, so it must never be shorter than any watchdog or the request deadline."""
    watchdogs = [settings.first_token_timeout_s, settings.inter_token_timeout_s]
    for override in settings.model_timeouts.values():
        watchdogs.extend(override.values())
    read = max(settings.request_deadline_s, *watchdogs) + 5.0
    return httpx.Timeout(connect=5.0, read=read, write=15.0, pool=5.0)
