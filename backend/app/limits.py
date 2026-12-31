"""Abuse limits for the public demo: per-IP sliding windows and a daily spend cap.

Counters live in process memory, which matches the single-worker design. They reset on restart.
"""

import ipaddress
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated

import asyncpg
from fastapi import Depends, HTTPException, Request

from app.api.deps import get_pool
from app.config import Settings

WINDOW_S = 60.0
MAX_TRACKED_CLIENTS = 10_000


class SlidingWindow:
    """At most `limit` hits per key in any `window_s` seconds.

    Memory is bounded by `max_keys * limit` timestamps. When the table is full the least recently
    accepted client is forgotten, so an attacker with many addresses can at worst reset counters.
    """

    def __init__(
        self,
        limit: int,
        *,
        window_s: float = WINDOW_S,
        max_keys: int = MAX_TRACKED_CLIENTS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window_s = window_s
        self._max_keys = max_keys
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()  # least recent first

    def __len__(self) -> int:
        return len(self._hits)

    def hit(self, key: str) -> float | None:
        """Record a hit and return None, or return the seconds to wait if over the limit.

        Refused hits are not recorded, so a client that keeps trying is not locked out for longer.
        """
        now = self._clock()
        cutoff = now - self._window_s
        while self._hits and next(iter(self._hits.values()))[-1] <= cutoff:
            self._hits.popitem(last=False)

        if self._limit <= 0:
            return self._window_s
        hits = self._hits.get(key)
        if hits is None:
            if len(self._hits) >= self._max_keys:
                self._hits.popitem(last=False)
            hits = self._hits[key] = deque()
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self._limit:
            return hits[0] + self._window_s - now
        hits.append(now)
        self._hits.move_to_end(key)
        return None


class Limits:
    def __init__(self, settings: Settings) -> None:
        self.general = SlidingWindow(settings.ip_requests_per_minute)
        self.llm = SlidingWindow(settings.ip_llm_requests_per_minute)
        # Slows password guessing and guest-account creation: 10 a minute by default.
        self.auth = SlidingWindow(max(1, settings.ip_requests_per_minute // 12))


def client_key(request: Request, trusted_proxy_hops: int) -> str:
    """The client's address, grouped by /64 for IPv6 because one user controls a whole /64.

    Each trusted proxy appends the address it saw, so only the last `trusted_proxy_hops` entries
    of X-Forwarded-For are reliable. Anything further left was sent by the client.
    """
    address = request.client.host if request.client else "unknown"
    if trusted_proxy_hops > 0:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for")).split(",")
        if len(forwarded) >= trusted_proxy_hops:
            address = forwarded[-trusted_proxy_hops].strip() or address
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address[:64]
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((int(ip), 64), strict=False))
    return str(ip)


def _limits(request: Request) -> Limits:
    state = request.app.state
    if not hasattr(state, "limits"):
        state.limits = Limits(state.settings)
    return state.limits


def _enforce(window: SlidingWindow, request: Request, message: str) -> None:
    wait = window.hit(client_key(request, request.app.state.settings.trusted_proxy_hops))
    if wait is not None:
        raise HTTPException(429, message, headers={"Retry-After": str(max(1, math.ceil(wait)))})


async def ip_limit(request: Request) -> None:
    _enforce(_limits(request).general, request, "Too many requests. Please slow down.")


async def auth_limit(request: Request) -> None:
    _enforce(_limits(request).auth, request, "Too many attempts. Try again in a minute.")


async def spent_today(pool: asyncpg.Pool) -> float:
    """Estimated provider spend since 00:00 UTC. Mock and local calls are priced at zero."""
    return float(
        await pool.fetchval(
            "SELECT coalesce(sum(cost_usd), 0) FROM llm_requests "
            "WHERE created_at >= date_trunc('day', now(), 'UTC')"
        )
    )


async def llm_limit(request: Request, pool: Annotated[asyncpg.Pool, Depends(get_pool)]) -> None:
    """Per-IP limit on model calls, plus the daily spend cap for the whole deployment.

    The cap is soft. A request's cost is known only once it finishes, so calls already in flight
    can overshoot it, and an agent run is checked when it starts rather than before every step.
    OpenAI embeddings are not counted. Set hard limits in the provider's own console as well.
    """
    _enforce(_limits(request).llm, request, "Too many AI requests. Try again in a minute.")
    if await spent_today(pool) >= request.app.state.settings.daily_spend_cap_usd:
        now = datetime.now(UTC)
        midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)
        raise HTTPException(
            429,
            {
                "type": "daily_spend_cap",
                "message": "The demo has reached its daily AI budget. It resets at 00:00 UTC.",
            },
            headers={"Retry-After": str(math.ceil((midnight - now).total_seconds()))},
        )
