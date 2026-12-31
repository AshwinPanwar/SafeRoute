"""The LLM gateway: picks providers in order, enforces the error policy and records what happened.

Decisions the architecture document leaves open:

- `model` may be a provider or model name, which moves matches to the front. An unknown name uses
  the configured order, so an existing OpenAI client works without changing its model setting.
  The response always names the model that really answered.
- An answer that ends normally with neither text nor a tool call is a failure for this request, so
  the next provider is tried. It does not count towards the breaker, because an odd prompt can
  cause it on a healthy provider. Empty answers cut by `length` or `content_filter` are returned
  as they are, since that reason is the information the caller needs.
- Once a provider has sent its finish reason the answer is complete. A stall or disconnect after
  that costs only the usage report, which is estimated instead.
- Reaching the overall deadline does not count towards the breaker: earlier providers may have
  used up the time.
"""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import UUID, uuid4

import asyncpg

from app.config import Settings
from app.gateway.logging import AttemptRecord, RequestRecord, write_request
from app.gateway.pricing import (
    estimate_cost,
    estimate_input_tokens,
    estimate_total_tokens,
    text_tokens,
)
from app.gateway.state import CallResult, InMemoryStateStore, Lease, StateKey, StateStore
from app.gateway.types import (
    CallContext,
    ChatRequest,
    Completion,
    ErrorKind,
    Gateway,
    GatewayError,
    GatewayEvent,
    ProviderAdapter,
    ProviderChunk,
    ProviderError,
    SkipReason,
    StatusEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from app.gateway.watchdog import StreamStalled, StreamWatchdog

logger = logging.getLogger("saferoute.gateway")

CLOSE_TIMEOUT_S = 5.0
# How long a caller waits for cleanup or logging before that work continues in the background.
CLEANUP_WAIT_S = 5.0
SHUTDOWN_WAIT_S = 10.0

_BREAKER_RESULT = {
    ErrorKind.SERVER_ERROR: CallResult.FAILURE,
    ErrorKind.CONNECTION: CallResult.FAILURE,
    ErrorKind.WATCHDOG_TIMEOUT: CallResult.FAILURE,
    ErrorKind.RATE_LIMITED: CallResult.RATE_LIMITED,
    ErrorKind.AUTH: CallResult.AUTH_REJECTED,
}


class _EmptyAnswer(ProviderError):
    def __init__(self) -> None:
        super().__init__(ErrorKind.SERVER_ERROR, "The provider returned an empty answer.")


@dataclass(slots=True)
class _Run:
    """One gateway request."""

    request: ChatRequest
    ctx: CallContext
    record: RequestRecord
    started: float
    deadline: float
    input_estimate: int
    # The caller holds output from an attempt that has not been withdrawn by `stream_reset`.
    has_partial_output: bool = False
    answer: "_Attempt | None" = None


@dataclass(slots=True)
class _Attempt:
    adapter: ProviderAdapter
    lease: Lease
    record: AttemptRecord
    started: float
    source: AsyncIterator[ProviderChunk] | None = None
    received: bool = False
    text: list[str] = field(default_factory=list)
    tool_calls: dict[int, ToolCall] = field(default_factory=dict)
    finish_reason: str = "stop"
    reported_usage: Usage | None = None
    reasoning_chars: int = 0

    def add_tool_delta(self, delta: ToolCallDelta) -> ToolCallDelta:
        """Accumulate a fragment. The first one always leaves with an ID, as clients require."""
        call = self.tool_calls.get(delta.index)
        if call is None:
            call = ToolCall(id=delta.id or f"call_{uuid4().hex}", name="", arguments="")
            self.tool_calls[delta.index] = call
            delta = replace(delta, id=call.id)
        call.name += delta.name or ""
        call.arguments += delta.arguments
        call.provider_data.update(delta.provider_data)
        return delta

    def finish_tool_calls(self) -> list[ToolCallDelta]:
        """Give calls without arguments a valid JSON object, for streams and completions alike."""
        missing = []
        for index, call in self.tool_calls.items():
            if not call.name:
                raise ProviderError(ErrorKind.SERVER_ERROR, "A tool call arrived without a name.")
            if not call.arguments.strip():
                call.arguments = "{}"
                missing.append(ToolCallDelta(index=index, arguments="{}"))
        return missing

    def output_tokens(self) -> int:
        characters = sum(map(len, self.text)) + self.reasoning_chars
        characters += sum(len(c.name) + len(c.arguments) for c in self.tool_calls.values())
        return text_tokens(characters)


class GatewayService(Gateway):
    def __init__(
        self,
        settings: Settings,
        adapters: list[ProviderAdapter],
        pool: asyncpg.Pool | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        store: StateStore | None = None,
    ) -> None:
        self._settings = settings
        self._adapters = adapters
        self._pool = pool
        self._clock = clock
        self._store = store or InMemoryStateStore(settings, clock=clock)
        self._background: set[asyncio.Task[None]] = set()

    # ---- Public interface ----

    async def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[GatewayEvent]:
        now = self._clock()
        run = _Run(
            request=request,
            ctx=ctx,
            record=RequestRecord(ctx.request_id, ctx.user_id, ctx.run_id, _loggable(request.model)),
            started=now,
            deadline=now + self._settings.request_deadline_s,
            input_estimate=estimate_input_tokens(request),
        )
        saved = False
        try:
            if not request.messages:
                raise GatewayError("bad_request", "At least one message is required.", status=400)
            async with aclosing(self._route(run)) as events:
                async for event in events:
                    yield event
            completion = self._completion(run)
            run.record.status = "succeeded"
            # Saved before the final events, so a caller that then reads the metrics sees it.
            saved = True
            await self._save(run)
            yield self._done(run)
            yield completion
        except GatewayError as exc:
            run.record.status = "failed"
            run.record.error_kind = exc.kind
            exc.attempts = [a.summary() for a in run.record.attempts]
            saved = True
            await self._save(run)
            yield StatusEvent(
                "failed", {"message": exc.message, "kind": exc.kind, "attempts": exc.attempts}
            )
            raise
        except Exception:
            run.record.status = "failed"
            run.record.error_kind = "internal_error"
            raise
        finally:
            if not saved:  # the caller left, or something unexpected broke
                await self._save(run)

    async def complete(self, request: ChatRequest, ctx: CallContext) -> Completion:
        """Buffered, so nothing has reached the caller and failover is always allowed."""
        async with aclosing(self.stream(request, replace(ctx, allow_reset=True))) as events:
            async for event in events:
                if isinstance(event, Completion):
                    return event
        raise RuntimeError("The stream ended without a completion.")

    async def health(self, user_id: UUID | None = None) -> list[dict[str, Any]]:
        """Live state. `user_id` selects that user's own state for the failure-injecting mock."""
        return [
            {
                "name": adapter.name,
                "model": adapter.model,
                **(await self._store.snapshot(_state_key(adapter, user_id))).as_dict(),
            }
            for adapter in self._adapters
        ]

    async def reset_provider(self, name: str, user_id: UUID | None = None) -> None:
        """Forget a provider's faults because its configuration changed."""
        for adapter in self._adapters:
            if adapter.name == name:
                await self._store.reset(_state_key(adapter, user_id))

    async def aclose(self) -> None:
        if self._background:
            await asyncio.wait(self._background, timeout=SHUTDOWN_WAIT_S)
        for adapter in self._adapters:
            await adapter.aclose()

    # ---- Routing ----

    def _candidates(self, model: str | None) -> list[ProviderAdapter]:
        if model in (None, "", "auto"):
            return self._adapters
        # Stable sort: matches come first and the configured order is otherwise kept.
        return sorted(self._adapters, key=lambda a: model not in (a.name, a.model))

    async def _route(self, run: _Run) -> AsyncGenerator[GatewayEvent, None]:
        """Try each provider at most once. Returns after a success, else raises GatewayError."""
        failed: tuple[str, str] | None = None  # the last provider tried, and why it failed
        skipped: tuple[str, str] | None = None
        last_error: ProviderError | None = None
        too_small = 0  # largest context window that has already proved too small
        tried = 0

        for adapter in self._candidates(run.request.model):
            if self._clock() >= run.deadline:
                raise _deadline_reached()
            gate: Lease | SkipReason
            if adapter.context_window <= too_small:
                gate = SkipReason.CONTEXT_TOO_SMALL
            elif run.request.tools and not getattr(adapter, "supports_tools", True):
                gate = SkipReason.TOOLS_UNSUPPORTED
            else:
                gate = await self._store.acquire(
                    _state_key(adapter, run.ctx.user_id), estimate_total_tokens(run.request)
                )
            record = AttemptRecord(adapter.name, adapter.model)
            run.record.attempts.append(record)
            if isinstance(gate, SkipReason):
                record.outcome, record.reason = "skipped", gate.value
                skipped = (adapter.name, gate.value)
                continue

            tried += 1
            attempt = _Attempt(adapter, gate, record, self._clock())
            announcements = self._announce(run, adapter, tried, failed or skipped)
            try:
                async with aclosing(self._attempt(run, attempt, announcements)) as events:
                    async for event in events:
                        yield event
                run.answer = attempt
                return
            except ProviderError as exc:
                last_error = exc
                failed = (adapter.name, exc.kind.value)
            if isinstance(last_error, StreamStalled):
                yield StatusEvent(
                    "watchdog_timeout",
                    {
                        "provider": adapter.name,
                        "phase": last_error.phase,
                        "timeout_s": last_error.timeout_s,
                    },
                )
            self._stop_if_final(run, last_error)
            if last_error.kind is ErrorKind.CONTEXT_LENGTH:
                too_small = max(too_small, adapter.context_window)

        raise _exhausted(run, last_error)

    def _announce(
        self, run: _Run, adapter: ProviderAdapter, number: int, previous: tuple[str, str] | None
    ) -> list[StatusEvent]:
        events = []
        if previous:
            origin, reason = previous
            if run.has_partial_output:
                events.append(StatusEvent("stream_reset", {"reason": reason}))
                run.has_partial_output = False
            events.append(
                StatusEvent(
                    "switching_provider", {"from": origin, "to": adapter.name, "reason": reason}
                )
            )
        trying = {"provider": adapter.name, "model": adapter.model, "attempt": number}
        return [*events, StatusEvent("trying_provider", trying)]

    @staticmethod
    def _stop_if_final(run: _Run, error: ProviderError) -> None:
        """Raise if the policy does not allow another provider."""
        if error.kind is ErrorKind.BAD_REQUEST:
            raise GatewayError("bad_request", error.message, status=400)
        if error.kind is ErrorKind.DEADLINE:
            raise _deadline_reached()
        if run.has_partial_output and not run.ctx.allow_reset:
            raise GatewayError(
                error.kind.value,
                "The answer was interrupted and cannot be continued. Please send it again.",
                status=503,
            )

    async def _attempt(
        self, run: _Run, attempt: _Attempt, announcements: list[StatusEvent]
    ) -> AsyncGenerator[GatewayEvent, None]:
        """Stream one provider. Whatever ends it, the lease is settled and the call closed."""
        record = attempt.record
        result = CallResult.NEUTRAL
        retry_after_s: float | None = None
        try:
            for event in announcements:
                yield event
            attempt.source = attempt.adapter.stream(run.request, run.ctx)
            watchdog = self._watch(run, attempt)
            while (chunk := await watchdog.next()) is not None:
                attempt.received = True
                attempt.reported_usage = chunk.usage or attempt.reported_usage
                attempt.finish_reason = chunk.finish_reason or attempt.finish_reason
                attempt.reasoning_chars += chunk.reasoning_chars
                calls = chunk.tool_calls
                if not run.request.parallel_tool_calls:
                    # Not every provider can be told, so further calls are dropped here.
                    first = next(iter(attempt.tool_calls), calls[0].index if calls else 0)
                    calls = [delta for delta in calls if delta.index == first]
                if not chunk.text and not calls:
                    continue
                if record.first_token_ms is None:
                    record.first_token_ms = self._ms_since(attempt.started)
                    run.record.first_token_ms = self._ms_since(run.started)
                    yield StatusEvent(
                        "streaming", {"provider": record.provider, "model": record.model}
                    )
                run.has_partial_output = True
                if chunk.text:
                    attempt.text.append(chunk.text)
                    yield TextDelta(chunk.text)
                for delta in calls:
                    yield attempt.add_tool_delta(delta)
            for delta in attempt.finish_tool_calls():
                yield delta
            if attempt.tool_calls and attempt.finish_reason == "stop":
                attempt.finish_reason = "tool_calls"  # some providers report a plain stop
            if not attempt.text and not attempt.tool_calls:
                if attempt.finish_reason not in ("length", "content_filter"):
                    raise _EmptyAnswer
            record.outcome = "succeeded"
            result = CallResult.SUCCESS
        except ProviderError as exc:
            record.outcome, record.reason = "failed", exc.kind.value
            retry_after_s = exc.retry_after_s
            if not isinstance(exc, _EmptyAnswer):
                result = _BREAKER_RESULT.get(exc.kind, CallResult.NEUTRAL)
            log = logger.error if exc.kind is ErrorKind.AUTH else logger.warning
            log(
                "provider rejected our credentials; skipped until its configuration changes"
                if exc.kind is ErrorKind.AUTH
                else "provider attempt failed",
                extra={
                    "llm_request_id": str(run.record.id),
                    "provider": record.provider,
                    "reason": record.reason,
                    "upstream_status": exc.status,
                },
                exc_info=exc.__cause__,
            )
            raise
        finally:
            record.latency_ms = self._ms_since(attempt.started)
            self._account(run, attempt)
            used = record.usage.tokens_in + record.usage.tokens_out
            await self._protected(self._release(attempt, result, used, retry_after_s))

    def _watch(self, run: _Run, attempt: _Attempt) -> StreamWatchdog:
        assert attempt.source is not None
        override = self._settings.model_timeouts.get(attempt.adapter.model, {})
        return StreamWatchdog(
            attempt.source,
            first_token_s=override.get("first_token_s", self._settings.first_token_timeout_s),
            inter_token_s=override.get("inter_token_s", self._settings.inter_token_timeout_s),
            deadline=run.deadline,
            clock=self._clock,
        )

    # ---- Accounting and cleanup ----

    def _account(self, run: _Run, attempt: _Attempt) -> None:
        """Reported usage when the provider finished, else an estimate of what was consumed."""
        record, reported = attempt.record, attempt.reported_usage
        if record.outcome == "succeeded" and reported:
            record.usage = replace(reported)
        elif attempt.received or (
            attempt.source is not None
            and (
                record.outcome != "failed"
                or record.reason in (ErrorKind.WATCHDOG_TIMEOUT, ErrorKind.DEADLINE)
            )
        ):
            # A provider bills for work it did even if the stream then died. Usage reported so
            # far can lag behind the output already seen.
            record.usage = Usage(
                (reported.tokens_in if reported else 0) or run.input_estimate,
                max(reported.tokens_out if reported else 0, attempt.output_tokens()),
            )
            record.usage_estimated = True
        # Otherwise the provider refused the call before doing any work, so usage stays zero.
        record.cost_usd = (
            record.usage.cost_usd
            if record.usage.cost_usd is not None
            else estimate_cost(record.provider, record.model, record.usage)
        )

    async def _release(
        self, attempt: _Attempt, result: CallResult, tokens: int, retry_after_s: float | None
    ) -> None:
        await self._store.settle(attempt.lease, result, tokens, retry_after_s)
        close = getattr(attempt.source, "aclose", None)
        if close is not None:
            async with asyncio.timeout(CLOSE_TIMEOUT_S):
                await close()

    async def _save(self, run: _Run) -> None:
        run.record.latency_ms = self._ms_since(run.started)
        await self._protected(write_request(self._pool, run.record))

    async def _protected(self, work: Coroutine[Any, Any, None]) -> None:
        """Run cleanup in its own task, so cancelling the caller cannot cut it short.

        `asyncio.wait` neither cancels the task nor raises its error. A failed log write must not
        turn an answer the user already has into an error, so failures are only logged.
        """
        task = asyncio.create_task(work)
        self._background.add(task)
        task.add_done_callback(self._cleanup_finished)
        await asyncio.wait({task}, timeout=CLEANUP_WAIT_S)

    def _cleanup_finished(self, task: asyncio.Task[None]) -> None:
        self._background.discard(task)
        if not task.cancelled() and (error := task.exception()):
            logger.error("gateway cleanup failed", exc_info=error)

    def _ms_since(self, start: float) -> int:
        return round((self._clock() - start) * 1000)

    # ---- Results ----

    def _completion(self, run: _Run) -> Completion:
        answer = run.answer
        assert answer is not None
        run.record.final = answer.record
        total = run.record.usage
        return Completion(
            request_id=run.record.id,
            provider=answer.record.provider,
            model=answer.record.model,
            text="".join(answer.text),
            tool_calls=[answer.tool_calls[i] for i in sorted(answer.tool_calls)],
            finish_reason=answer.finish_reason,
            usage=answer.record.usage,
            cost_usd=run.record.cost_usd,
            total_tokens=total.tokens_in + total.tokens_out,
        )

    @staticmethod
    def _done(run: _Run) -> StatusEvent:
        """Tokens and cost cover every attempt, matching the saved record."""
        record = run.record
        assert record.final is not None
        return StatusEvent(
            "done",
            {
                "provider": record.final.provider,
                "model": record.final.model,
                "latency_ms": record.latency_ms,
                "first_token_ms": record.first_token_ms,
                "tokens_in": record.usage.tokens_in,
                "tokens_out": record.usage.tokens_out,
                "cost_usd": record.cost_usd,
                "request_id": str(record.id),
                "attempts": [a.summary() for a in record.attempts],
            },
        )


def _state_key(adapter: ProviderAdapter, user_id: UUID | None) -> StateKey:
    per_user = getattr(adapter, "per_user_state", False)
    return StateKey(adapter.name, user_id if per_user else None)


def _loggable(model: str | None) -> str | None:
    """PostgreSQL rejects NUL and lone surrogates. A failed insert would hide the cost of the call
    from the daily spend cap, so the caller must not be able to cause one."""
    return None if model is None else "".join(filter(str.isprintable, model))[:200]


def _deadline_reached() -> GatewayError:
    return GatewayError(
        ErrorKind.DEADLINE.value, "No answer was completed within the time limit.", status=503
    )


def _exhausted(run: _Run, last_error: ProviderError | None) -> GatewayError:
    if last_error and last_error.kind is ErrorKind.CONTEXT_LENGTH:
        return GatewayError(
            ErrorKind.CONTEXT_LENGTH.value,
            "The conversation is too long for every available provider. Shorten it and try again.",
            status=503,
        )
    tried = ", ".join(f"{a.provider} ({a.reason})" for a in run.record.attempts)
    return GatewayError(
        "no_provider_available",
        f"No AI provider could answer: {tried}." if tried else "No AI provider is configured.",
        status=503,
    )
