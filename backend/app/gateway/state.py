"""Provider health and budget state behind a `StateStore`.

`acquire` and `settle` are the whole protocol: a call may start only with a lease, and settling the
lease records its result, corrects its token reservation and frees a half-open probe together.
That makes it impossible to take a probe slot on one path and forget it on another.

The in-memory store is atomic because its methods never await. A shared store, such as one using
Redis scripts, would need each method to be one atomic operation.
"""

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol
from uuid import UUID

from app.config import Settings
from app.gateway.breaker import CircuitBreaker, Permit
from app.gateway.budget import RateBudget, Reservation
from app.gateway.types import SkipReason

MAX_SCOPED_STATES = 5_000


@dataclass(frozen=True, slots=True)
class StateKey:
    """`scope` gives a provider separate state per user. Only the failure-injecting mock uses it,
    so one demo visitor opening its breaker does not affect anyone else."""

    provider: str
    scope: UUID | None = None


class CallResult(Enum):
    SUCCESS = auto()
    FAILURE = auto()  # counts towards the breaker
    NEUTRAL = auto()  # says nothing about provider health: cancelled, or a bad request
    RATE_LIMITED = auto()
    AUTH_REJECTED = auto()


@dataclass(frozen=True, slots=True)
class Lease:
    key: StateKey
    permit: Permit
    reservation: Reservation


@dataclass(frozen=True, slots=True)
class ProviderSnapshot:
    state: str
    misconfigured: bool
    cooldown_s: float
    failures_in_window: int
    open_remaining_s: float
    requests_used: int
    request_limit: int | None
    tokens_used: int
    token_limit: int | None

    def as_dict(self) -> dict[str, Any]:
        def usage(used: int, limit: int | None) -> dict[str, int | None]:
            return {"used": used, "limit": limit}

        return {
            "state": self.state,
            "misconfigured": self.misconfigured,
            "cooldown_s": round(self.cooldown_s, 1),
            "failures_in_window": self.failures_in_window,
            "open_remaining_s": round(self.open_remaining_s, 1),
            "rpm": usage(self.requests_used, self.request_limit),
            "tpm": usage(self.tokens_used, self.token_limit),
        }


class StateStore(Protocol):
    async def acquire(self, key: StateKey, tokens: int) -> Lease | SkipReason:
        """Atomically check every gate, then reserve budget and, if half-open, the probe."""
        ...

    async def settle(
        self, lease: Lease, result: CallResult, tokens: int, retry_after_s: float | None = None
    ) -> None:
        """Must be called exactly once per lease, however the call ended."""
        ...

    async def reset(self, key: StateKey) -> None:
        """The provider's configuration changed: forget its faults, but keep its usage."""
        ...

    async def snapshot(self, key: StateKey) -> ProviderSnapshot: ...


class _ProviderState:
    def __init__(self, settings: Settings, provider: str) -> None:
        limits = settings.provider_limits.get(provider, {})
        self.breaker = CircuitBreaker(
            threshold=settings.breaker_failure_threshold,
            window_s=settings.breaker_window_s,
            open_s=settings.breaker_open_s,
        )
        self.budget = RateBudget(
            rpm=limits.get("rpm"), tpm=limits.get("tpm"), ratio=settings.rate_buffer_ratio
        )
        self.misconfigured = False
        self.cooldown_until = 0.0
        self.config_version = 0


@dataclass(frozen=True, slots=True)
class _MemoryLease(Lease):
    state: _ProviderState
    config_version: int


class InMemoryStateStore:
    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._settings = settings
        self._clock = clock
        self._shared: dict[str, _ProviderState] = {}
        self._scoped: OrderedDict[StateKey, _ProviderState] = OrderedDict()

    def _state(self, key: StateKey) -> _ProviderState:
        if key.scope is None:
            if key.provider not in self._shared:
                self._shared[key.provider] = _ProviderState(self._settings, key.provider)
            return self._shared[key.provider]
        if key not in self._scoped:
            if len(self._scoped) >= MAX_SCOPED_STATES:
                self._scoped.popitem(last=False)
            self._scoped[key] = _ProviderState(self._settings, key.provider)
        self._scoped.move_to_end(key)
        return self._scoped[key]

    async def acquire(self, key: StateKey, tokens: int) -> Lease | SkipReason:
        now = self._clock()
        state = self._state(key)
        if state.misconfigured:
            return SkipReason.MISCONFIGURED
        if now < state.cooldown_until:
            return SkipReason.COOLDOWN
        if not state.breaker.available(now):
            return SkipReason.CIRCUIT_OPEN
        reservation = state.budget.reserve(tokens, now)
        if reservation is None:
            return SkipReason.RATE_BUDGET
        permit = state.breaker.acquire(now)
        assert permit is not None  # nothing has awaited since `available`
        return _MemoryLease(key, permit, reservation, state, state.config_version)

    async def settle(
        self, lease: Lease, result: CallResult, tokens: int, retry_after_s: float | None = None
    ) -> None:
        assert isinstance(lease, _MemoryLease)
        now = self._clock()
        state = lease.state
        state.budget.correct(lease.reservation, tokens)
        if result is CallResult.SUCCESS:
            state.breaker.succeed(lease.permit)
        elif result is CallResult.FAILURE:
            state.breaker.fail(lease.permit, now)
        else:
            state.breaker.release(lease.permit)
        if lease.config_version != state.config_version:
            return  # the fault belongs to a configuration that has since been replaced
        if result is CallResult.AUTH_REJECTED:
            state.misconfigured = True
        elif result is CallResult.RATE_LIMITED:
            default = self._settings.default_rate_limit_cooldown_s
            wait = default if retry_after_s is None else max(0.0, retry_after_s)
            # Concurrent 429s may disagree. The longest wait is the safe one.
            state.cooldown_until = max(state.cooldown_until, now + wait)

    async def reset(self, key: StateKey) -> None:
        state = self._state(key)
        state.breaker.reset()
        state.misconfigured = False
        state.cooldown_until = 0.0
        state.config_version += 1

    async def snapshot(self, key: StateKey) -> ProviderSnapshot:
        now = self._clock()
        state = self._state(key)
        requests_used, tokens_used = state.budget.used(now)
        return ProviderSnapshot(
            state=state.breaker.state(now),
            misconfigured=state.misconfigured,
            cooldown_s=max(0.0, state.cooldown_until - now),
            failures_in_window=state.breaker.failures_in_window(now),
            open_remaining_s=state.breaker.open_remaining_s(now),
            requests_used=requests_used,
            request_limit=state.budget.request_limit,
            tokens_used=tokens_used,
            token_limit=state.budget.token_limit,
        )
