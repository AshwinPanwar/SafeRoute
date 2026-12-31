from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi import Depends
from starlette.requests import Request

from app.limits import Limits, SlidingWindow, client_key, llm_limit, spent_today


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def request_from(host: str, forwarded: str | None = None) -> Request:
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "client": (host, 1), "headers": headers})


def test_window_slides_rather_than_resetting():
    clock = Clock()
    window = SlidingWindow(2, clock=clock)
    assert window.hit("a") is None
    clock.now = 40
    assert window.hit("a") is None
    assert window.hit("a") == 20
    assert window.hit("b") is None  # other clients are unaffected
    clock.now = 60
    assert window.hit("a") is None
    assert window.hit("a") == 40  # the hit at t=40 still counts


def test_refused_hits_do_not_extend_the_wait():
    clock = Clock()
    window = SlidingWindow(1, clock=clock)
    window.hit("a")
    for clock.now in range(1, 60):
        assert window.hit("a") == 60 - clock.now
    clock.now = 60
    assert window.hit("a") is None


def test_memory_is_bounded_and_idle_clients_are_dropped():
    clock = Clock()
    window = SlidingWindow(5, max_keys=100, clock=clock)
    for i in range(1000):
        window.hit(str(i))
    assert len(window) == 100
    clock.now = 60
    window.hit("new")
    assert len(window) == 1


def test_eviction_removes_the_least_recent_client():
    window = SlidingWindow(2, max_keys=2, clock=Clock())
    window.hit("a")
    window.hit("b")
    window.hit("a")
    window.hit("c")  # evicts b
    assert window.hit("a") is not None


@pytest.mark.parametrize(
    ("hops", "forwarded", "expected"),
    [
        (0, "1.1.1.1", "10.0.0.1"),  # untrusted, so ignored
        (1, "6.6.6.6, 2.2.2.2", "2.2.2.2"),  # the left entry is client-supplied
        (2, "6.6.6.6, 2.2.2.2, 3.3.3.3", "2.2.2.2"),
        (2, "2.2.2.2", "10.0.0.1"),  # shorter than the trusted chain
        (1, None, "10.0.0.1"),
        (1, "2001:db8:1:2:3:4:5:6", "2001:db8:1:2::/64"),
        (1, "::ffff:2.2.2.2", "2.2.2.2"),
    ],
)
def test_client_address(hops, forwarded, expected):
    assert client_key(request_from("10.0.0.1", forwarded), hops) == expected


async def test_auth_endpoints_have_a_stricter_limit(client, base_app, settings):
    base_app.state.limits = Limits(settings.model_copy(update={"ip_requests_per_minute": 36}))
    statuses = [(await client.post("/api/auth/guest", json={})).status_code for _ in range(4)]
    assert statuses == [200, 200, 200, 429]
    blocked = await client.post("/api/auth/login", json={"email": "a@b.co", "password": "x"})
    assert blocked.status_code == 429
    assert blocked.json()["error"]["type"] == "rate_limited"
    assert 1 <= int(blocked.headers["retry-after"]) <= 60


async def spend(pool, cost, *, before_midnight=timedelta(0)):
    """Log a request at 00:00 UTC today, or shortly before it."""
    await pool.execute(
        "INSERT INTO llm_requests (id, status, latency_ms, cost_usd, created_at) VALUES ($1, "
        "'failed', 1, $2, date_trunc('day', now(), 'UTC') - $3::interval)",
        uuid4(),
        cost,
        before_midnight,
    )


async def test_only_todays_spend_counts(pool):
    await spend(pool, 5, before_midnight=timedelta(seconds=1))
    assert await spent_today(pool) == 0
    await spend(pool, 0.25)
    await spend(pool, 0)  # a mock call
    assert await spent_today(pool) == 0.25


async def test_spend_cap_blocks_model_calls(client, base_app, pool, settings):
    @base_app.get("/ask", dependencies=[Depends(llm_limit)])
    async def ask():
        return {}

    await spend(pool, settings.daily_spend_cap_usd - 0.01)
    assert (await client.get("/ask")).status_code == 200
    await spend(pool, 0.01)
    blocked = await client.get("/ask")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["type"] == "daily_spend_cap"
    assert 1 <= int(blocked.headers["retry-after"]) <= 86_400


async def test_llm_requests_have_their_own_limit(client, base_app, settings):
    base_app.state.limits = Limits(settings.model_copy(update={"ip_llm_requests_per_minute": 1}))

    @base_app.get("/ask", dependencies=[Depends(llm_limit)])
    async def ask():
        return {}

    assert [(await client.get("/ask")).status_code for _ in range(2)] == [200, 429]
    assert (await client.post("/api/auth/guest", json={})).status_code == 200
