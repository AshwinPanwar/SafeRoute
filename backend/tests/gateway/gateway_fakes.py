"""Scripted providers and an event loop whose time is virtual.

The virtual loop jumps to the next timer whenever nothing is ready to run, so real 10-second
deadlines are tested exactly and without waiting. A test that would hang forever fails instead.
"""

import asyncio
import functools
from collections.abc import AsyncIterator
from contextlib import aclosing

from app.config import Settings
from app.gateway.service import GatewayService
from app.gateway.types import (
    CallContext,
    ChatMessage,
    ChatRequest,
    ErrorKind,
    GatewayError,
    ProviderChunk,
    ProviderError,
    StatusEvent,
    TextDelta,
    ToolCallDelta,
    Usage,
)


class _VirtualSelector:
    def __init__(self, loop: "VirtualLoop", selector) -> None:
        self._loop = loop
        self._selector = selector

    def select(self, timeout=None):
        if timeout is None:
            raise AssertionError("deadlock: every task is waiting and no timer is set")
        events = self._selector.select(0)
        if not events:
            self._loop.now += timeout
        return events

    def __getattr__(self, name):
        return getattr(self._selector, name)


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self.now = 1_000.0
        super().__init__()
        self._selector = _VirtualSelector(self, self._selector)

    def time(self) -> float:
        return self.now


def virtual_time(test):
    """Run an async test on the virtual loop."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        with asyncio.Runner(loop_factory=VirtualLoop) as runner:
            runner.run(test(*args, **kwargs))

    return run


def now() -> float:
    return asyncio.get_running_loop().time()


HANG = object()
KEEP_ALIVE = ProviderChunk()


def text(value: str) -> ProviderChunk:
    return ProviderChunk(text=value)


def end(tokens_in: int = 10, tokens_out: int = 5, reason: str = "stop") -> ProviderChunk:
    return ProviderChunk(finish_reason=reason, usage=Usage(tokens_in, tokens_out))


def answer(value: str = "hello", **usage) -> list:
    return [text(value), end(**usage)]


def error(kind: ErrorKind, **kwargs) -> ProviderError:
    return ProviderError(kind, f"upstream {kind.value}", **kwargs)


class ScriptedAdapter:
    """Plays one script per call and repeats the last. A step is a chunk, a delay in seconds, an
    exception to raise, or HANG."""

    def __init__(self, name: str, *scripts: list, context_window: int = 1000, model=None) -> None:
        self.name = name
        self.model = model or f"{name}-model"
        self.context_window = context_window
        self.scripts = scripts or (answer(f"from {name}"),)
        self.calls = 0
        self.open = 0  # streams started and not yet cleaned up

    async def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[ProviderChunk]:
        script = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        self.open += 1
        try:
            for step in script:
                if step is HANG:
                    await asyncio.Event().wait()
                elif isinstance(step, int | float):
                    await asyncio.sleep(step)
                elif isinstance(step, Exception):
                    raise step
                else:
                    yield step
        finally:
            try:
                await asyncio.sleep(0)  # real cleanup suspends too
            finally:
                self.open -= 1  # httpcore shields its own close in the same way

    async def aclose(self) -> None:
        return None


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, environment="test", **overrides)


def make_gateway(*adapters, **overrides) -> GatewayService:
    return GatewayService(make_settings(**overrides), list(adapters), None, clock=now)


def ask(content: str = "hi", **fields) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=content)], **fields)


class Outcome:
    """Everything one `stream` call produced."""

    def __init__(self) -> None:
        self.events: list = []
        self.error: GatewayError | None = None

    @property
    def statuses(self) -> list[str]:
        return [e.type for e in self.events if isinstance(e, StatusEvent)]

    def status(self, kind: str) -> dict:
        return next(e.data for e in self.events if isinstance(e, StatusEvent) and e.type == kind)

    @property
    def text(self) -> str:
        """What a client that honours resets ends up with."""
        shown = ""
        for event in self.events:
            if isinstance(event, TextDelta):
                shown += event.text
            elif isinstance(event, StatusEvent) and event.type == "stream_reset":
                shown = ""
        return shown

    @property
    def tool_deltas(self) -> list[ToolCallDelta]:
        return [e for e in self.events if isinstance(e, ToolCallDelta)]

    @property
    def completion(self):
        return self.events[-1]


async def run(gateway: GatewayService, request: ChatRequest | None = None, **ctx) -> Outcome:
    outcome = Outcome()
    async with aclosing(gateway.stream(request or ask(), CallContext(**ctx))) as events:
        try:
            async for event in events:
                outcome.events.append(event)
        except GatewayError as exc:
            outcome.error = exc
    return outcome


async def state_of(gateway: GatewayService, name: str, user_id=None) -> dict:
    return next(p for p in await gateway.health(user_id) if p["name"] == name)
