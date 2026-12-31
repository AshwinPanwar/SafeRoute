"""Breaker transitions, budgets and leases, driven by a manual clock."""

from uuid import uuid4

import pytest
from gateway_fakes import make_settings

from app.gateway import state as state_module
from app.gateway.breaker import CircuitBreaker
from app.gateway.budget import RateBudget
from app.gateway.state import CallResult, InMemoryStateStore, Lease, StateKey
from app.gateway.types import SkipReason

KEY = StateKey("p")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def breaker() -> CircuitBreaker:
    return CircuitBreaker(threshold=5, window_s=60, open_s=30)


def trip(b: CircuitBreaker, now: float = 0) -> None:
    for _ in range(5):
        b.fail(b.acquire(now), now)


def test_opens_on_the_fifth_failure_within_the_window():
    b = breaker()
    for _ in range(4):
        b.fail(b.acquire(0), 0)
    assert b.state(0) == "closed"
    b.fail(b.acquire(59), 59)
    assert b.state(59) == "open"
    assert b.acquire(59) is None


def test_failures_older_than_the_window_do_not_count():
    b = breaker()
    for _ in range(4):
        b.fail(b.acquire(0), 0)
    b.fail(b.acquire(60), 60)
    assert b.state(60) == "closed"
    assert b.failures_in_window(60) == 1


def test_half_open_allows_exactly_one_probe_and_success_closes():
    b = breaker()
    trip(b)
    assert b.acquire(29.9) is None
    probe = b.acquire(30)
    assert probe.probe
    assert b.acquire(30) is None
    b.succeed(probe)
    assert b.state(30) == "closed"
    assert b.failures_in_window(30) == 0


def test_failed_probe_reopens_for_a_full_period():
    b = breaker()
    trip(b)
    b.fail(b.acquire(30), 35)
    assert b.state(64.9) == "open"
    assert b.state(65) == "half_open"


def test_released_probe_leaves_the_breaker_half_open_for_the_next_caller():
    b = breaker()
    trip(b)
    b.release(b.acquire(30))
    assert b.state(30) == "half_open"
    assert b.acquire(30).probe


def test_results_from_before_the_breaker_opened_are_ignored():
    b = breaker()
    slow_success, slow_failure, slow_neutral = (b.acquire(0) for _ in range(3))
    trip(b)
    b.succeed(slow_success)
    assert b.state(1) == "open"
    probe = b.acquire(30)
    b.release(slow_neutral)
    assert b.acquire(30) is None, "an old call must not free the current probe's slot"
    b.fail(slow_failure, 31)
    assert b.state(31) == "half_open", "an old failure must not reopen it"
    b.succeed(probe)
    assert b.state(31) == "closed"


def test_budget_is_buffered_and_rolls():
    budget = RateBudget(rpm=10, tpm=1000, ratio=0.85)
    assert (budget.request_limit, budget.token_limit) == (8, 850)
    assert budget.reserve(850, 0)
    assert budget.reserve(1, 59.9) is None
    assert budget.reserve(1, 60)


def test_budget_limits_requests():
    budget = RateBudget(rpm=2, tpm=None, ratio=1)
    assert budget.reserve(1, 0) and budget.reserve(1, 0)
    assert budget.reserve(1, 0) is None


def test_budget_correction_frees_tokens_but_keeps_the_request():
    budget = RateBudget(rpm=None, tpm=100, ratio=1)
    reservation = budget.reserve(100, 0)
    budget.correct(reservation, 10)
    assert budget.used(0) == (1, 10)


def store(clock: Clock, **overrides) -> InMemoryStateStore:
    return InMemoryStateStore(make_settings(**overrides), clock=clock)


async def test_a_skip_for_budget_does_not_take_the_probe(clock):
    s = store(clock, provider_limits={"p": {"tpm": 100}}, rate_buffer_ratio=1, breaker_open_s=1)
    for _ in range(5):
        await s.settle(await s.acquire(KEY, 1), CallResult.FAILURE, 1)
    clock.now = 2
    assert await s.acquire(KEY, 1000) is SkipReason.RATE_BUDGET
    assert isinstance(await s.acquire(KEY, 1), Lease)


@pytest.mark.parametrize(
    "result", [CallResult.NEUTRAL, CallResult.RATE_LIMITED, CallResult.AUTH_REJECTED]
)
async def test_every_non_verdict_returns_the_probe(clock, result):
    s = store(clock)
    for _ in range(5):
        await s.settle(await s.acquire(KEY, 1), CallResult.FAILURE, 1)
    clock.now = 30
    lease = await s.acquire(KEY, 1)
    assert await s.acquire(KEY, 1) is SkipReason.CIRCUIT_OPEN
    await s.settle(lease, result, 0, retry_after_s=5)
    if result is CallResult.AUTH_REJECTED:
        assert await s.acquire(KEY, 1) is SkipReason.MISCONFIGURED
        return
    if result is CallResult.RATE_LIMITED:
        assert await s.acquire(KEY, 1) is SkipReason.COOLDOWN
        clock.now = 35
    assert (await s.acquire(KEY, 1)).permit.probe


async def test_cooldown_uses_retry_after_or_the_default_and_never_shrinks(clock):
    s = store(clock, default_rate_limit_cooldown_s=20)
    first, second = await s.acquire(KEY, 1), await s.acquire(KEY, 1)
    await s.settle(first, CallResult.RATE_LIMITED, 0)
    assert (await s.snapshot(KEY)).cooldown_s == 20
    await s.settle(second, CallResult.RATE_LIMITED, 0, retry_after_s=3)
    assert (await s.snapshot(KEY)).cooldown_s == 20
    clock.now = 20
    assert isinstance(await s.acquire(KEY, 1), Lease)


async def test_reset_clears_faults_keeps_usage_and_ignores_older_calls(clock):
    s = store(clock)
    stale = await s.acquire(KEY, 7)
    await s.settle(await s.acquire(KEY, 5), CallResult.AUTH_REJECTED, 5)
    await s.reset(KEY)
    await s.settle(stale, CallResult.AUTH_REJECTED, 7)
    snapshot = await s.snapshot(KEY)
    assert not snapshot.misconfigured
    assert snapshot.tokens_used == 12


async def test_scoped_state_is_separate_and_bounded(clock, monkeypatch):
    monkeypatch.setattr(state_module, "MAX_SCOPED_STATES", 2)
    s = store(clock)
    keys = [StateKey("p", uuid4()) for _ in range(3)]
    lease = await s.acquire(keys[0], 1)
    await s.settle(lease, CallResult.AUTH_REJECTED, 0)
    assert await s.acquire(keys[0], 1) is SkipReason.MISCONFIGURED
    assert isinstance(await s.acquire(keys[1], 1), Lease)
    assert isinstance(await s.acquire(KEY, 1), Lease)
    await s.acquire(keys[2], 1)
    assert len(s._scoped) == 2
    await s.settle(lease, CallResult.NEUTRAL, 0)  # its state was evicted: harmless
