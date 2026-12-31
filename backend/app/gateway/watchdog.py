"""Silent-stream watchdog around one provider stream."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Literal

from app.gateway.types import ErrorKind, ProviderChunk, ProviderError

Phase = Literal["first_token", "inter_token"]

# After the finish reason only a usage report can follow. The answer is complete, so waiting
# longer than this for it would delay the user for nothing.
USAGE_GRACE_S = 2.0


class StreamStalled(ProviderError):
    def __init__(self, phase: Phase, timeout_s: float) -> None:
        super().__init__(
            ErrorKind.WATCHDOG_TIMEOUT, f"No output for {timeout_s:g}s while waiting ({phase})."
        )
        self.phase: Phase = phase
        self.timeout_s = timeout_s


def _is_progress(chunk: ProviderChunk) -> bool:
    """Text, tool calls and hidden reasoning. Keep-alives and usage reports are not progress."""
    return bool(chunk.text or chunk.tool_calls or chunk.reasoning or chunk.finish_reason)


class StreamWatchdog:
    """Reads chunks and raises when the provider goes quiet or the request deadline passes.

    Only time spent waiting for the provider counts towards a stall. The timer restarts when the
    caller asks for the next chunk, so a client that reads slowly cannot make a healthy provider
    look stalled. Chunks without progress leave the timer running.

    The caller must still close the source: a stall detected between reads leaves it open.
    """

    def __init__(
        self,
        source: AsyncIterator[ProviderChunk],
        *,
        first_token_s: float,
        inter_token_s: float,
        deadline: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source = source
        self._first_token_s = first_token_s
        self._inter_token_s = inter_token_s
        self._deadline = deadline
        self._clock = clock
        self._phase: Phase = "first_token"
        self._waiting_since: float | None = None
        self._finished = False

    async def next(self) -> ProviderChunk | None:
        """The next chunk, or None once the answer is complete."""
        if self._waiting_since is None:
            self._waiting_since = self._clock()
        try:
            chunk = await self._read(self._waiting_since)
        except ProviderError:
            if self._finished:
                return None  # losing the usage report does not invalidate a complete answer
            raise
        if chunk is None:
            if not self._finished:
                raise ProviderError(ErrorKind.CONNECTION, "The stream ended without finishing.")
            return None
        if _is_progress(chunk):
            self._phase = "inter_token"
            self._waiting_since = None
        if chunk.finish_reason:
            self._finished = True
        return chunk

    async def _read(self, since: float) -> ProviderChunk | None:
        limit = self._first_token_s if self._phase == "first_token" else self._inter_token_s
        if self._finished:
            limit = min(limit, USAGE_GRACE_S)
        expires = min(since + limit, self._deadline)
        remaining = expires - self._clock()
        if remaining <= 0:  # a flood of keep-alives may never let the timer below fire
            raise self._expired(since, limit)
        timer = asyncio.timeout(remaining)
        try:
            async with timer:
                chunk = await anext(self._source, None)
        except Exception as exc:
            # An adapter may turn the timer's cancellation into its own error, so ask the timer.
            if timer.expired():
                raise self._expired(since, limit) from None
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(
                ErrorKind.SERVER_ERROR, f"Unexpected {type(exc).__name__} from the adapter."
            ) from exc
        if chunk is None and timer.expired():  # the adapter absorbed the cancellation and returned
            raise self._expired(since, limit)
        return chunk

    def _expired(self, since: float, limit: float) -> ProviderError:
        if self._deadline <= since + limit:
            return ProviderError(ErrorKind.DEADLINE, "The request reached its overall deadline.")
        return StreamStalled(self._phase, limit)
