"""Latency, cost and fallback summaries for the signed-in user, computed in PostgreSQL."""

from datetime import timedelta
from typing import Annotated, Any
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query

from app.api.deps import get_pool
from app.auth import CurrentUser

router = APIRouter(prefix="/api/metrics", tags=["metrics"])

MAX_HOURS = 24 * 30
RECENT_REQUESTS = 25

# Latency percentiles cover successful requests only. A fast failure would flatter them.
_PERCENTILES = """
percentile_cont(0.5) WITHIN GROUP (ORDER BY r.latency_ms)
    FILTER (WHERE r.status = 'succeeded') AS p50_ms,
percentile_cont(0.95) WITHIN GROUP (ORDER BY r.latency_ms)
    FILTER (WHERE r.status = 'succeeded') AS p95_ms
"""

# A fallback request was answered after at least one provider failed or was skipped.
_SUMMARY = f"""
SELECT count(*) AS requests,
       count(*) FILTER (WHERE r.status = 'succeeded') AS succeeded,
       count(*) FILTER (WHERE r.status = 'failed') AS failed,
       count(*) FILTER (WHERE r.status = 'cancelled') AS cancelled,
       count(*) FILTER (WHERE r.status = 'succeeded' AND EXISTS (
           SELECT 1 FROM provider_attempts a
           WHERE a.request_id = r.id AND a.outcome IN ('failed', 'skipped')
       )) AS fallback_requests,
       coalesce(sum(r.tokens_in), 0) AS tokens_in,
       coalesce(sum(r.tokens_out), 0) AS tokens_out,
       coalesce(sum(r.cost_usd), 0)::float8 AS cost_usd,
       {_PERCENTILES},
       percentile_cont(0.5) WITHIN GROUP (ORDER BY r.first_token_ms)
           FILTER (WHERE r.status = 'succeeded') AS first_token_p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY r.first_token_ms)
           FILTER (WHERE r.status = 'succeeded') AS first_token_p95_ms
FROM llm_requests r
WHERE r.user_id = $1 AND r.created_at >= now() - $2::interval
"""

_REASONS = """
SELECT a.fallback_reason AS reason, count(*) AS count
FROM provider_attempts a JOIN llm_requests r ON r.id = a.request_id
WHERE r.user_id = $1 AND r.created_at >= now() - $2::interval AND a.fallback_reason IS NOT NULL
GROUP BY a.fallback_reason
ORDER BY count DESC, reason
"""

_PROVIDERS = """
SELECT a.provider,
       count(*) AS attempts,
       count(*) FILTER (WHERE a.outcome = 'succeeded') AS succeeded,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY a.latency_ms)
           FILTER (WHERE a.outcome = 'succeeded') AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY a.latency_ms)
           FILTER (WHERE a.outcome = 'succeeded') AS p95_ms,
       coalesce(sum(a.cost_usd), 0)::float8 AS cost_usd
FROM provider_attempts a JOIN llm_requests r ON r.id = a.request_id
WHERE r.user_id = $1 AND r.created_at >= now() - $2::interval AND a.outcome <> 'skipped'
GROUP BY a.provider
ORDER BY attempts DESC, a.provider
"""

# Buckets are aligned to the epoch, and empty ones are included so charts show gaps truthfully.
_TIMESERIES = f"""
WITH buckets AS (
    SELECT generate_series(
        date_bin($3::interval, now() - $2::interval, 'epoch'::timestamptz),
        date_bin($3::interval, now(), 'epoch'::timestamptz),
        $3::interval
    ) AS bucket
)
SELECT b.bucket,
       count(r.id) AS requests,
       count(r.id) FILTER (WHERE r.status = 'failed') AS failed,
       {_PERCENTILES},
       coalesce(sum(r.cost_usd), 0)::float8 AS cost_usd
FROM buckets b
LEFT JOIN llm_requests r
    ON r.user_id = $1 AND r.created_at >= now() - $2::interval
    AND r.created_at >= b.bucket AND r.created_at < b.bucket + $3::interval
GROUP BY b.bucket
ORDER BY b.bucket
"""

_RECENT = """
SELECT r.id, r.created_at, r.status, r.final_provider, r.final_model, r.latency_ms,
       r.first_token_ms, r.tokens_in, r.tokens_out, r.cost_usd::float8 AS cost_usd, r.error_kind,
       coalesce(a.attempts, '[]'::jsonb) AS attempts
FROM llm_requests r
LEFT JOIN LATERAL (
    SELECT jsonb_agg(jsonb_build_object(
        'provider', provider, 'outcome', outcome,
        'reason', fallback_reason, 'latency_ms', latency_ms
    ) ORDER BY position) AS attempts
    FROM provider_attempts WHERE request_id = r.id
) a ON true
WHERE r.user_id = $1 AND r.created_at >= now() - $2::interval
ORDER BY r.created_at DESC, r.id
LIMIT $3
"""

_TOTALS = (
    "requests",
    "succeeded",
    "failed",
    "cancelled",
    "fallback_requests",
    "tokens_in",
    "tokens_out",
    "cost_usd",
)
_LATENCY = ("p50_ms", "p95_ms", "first_token_p50_ms", "first_token_p95_ms")


def _bucket(hours: int) -> timedelta:
    if hours <= 2:
        return timedelta(minutes=5)
    if hours <= 72:
        return timedelta(hours=1)
    return timedelta(days=1)


@router.get("")
async def metrics(
    user: CurrentUser,
    pool: Annotated[asyncpg.Pool, Depends(get_pool)],
    hours: Annotated[int, Query(ge=1, le=MAX_HOURS)] = 24,
) -> dict[str, Any]:
    # One snapshot, so a request finishing between queries cannot make the parts disagree.
    async with (
        pool.acquire() as conn,
        conn.transaction(isolation="repeatable_read", readonly=True),
    ):
        return await _read(conn, user.id, hours)


async def _read(conn: asyncpg.Connection, user_id: UUID, hours: int) -> dict[str, Any]:
    window = timedelta(hours=hours)
    summary = await conn.fetchrow(_SUMMARY, user_id, window)
    reasons = await conn.fetch(_REASONS, user_id, window)
    providers = await conn.fetch(_PROVIDERS, user_id, window)
    timeseries = await conn.fetch(_TIMESERIES, user_id, window, _bucket(hours))
    recent = await conn.fetch(_RECENT, user_id, window, RECENT_REQUESTS)
    return {
        "scope": "user",
        "totals": {k: summary[k] for k in _TOTALS},
        "latency": {k: summary[k] for k in _LATENCY},
        "fallback_reasons": [dict(r) for r in reasons],
        "providers": [dict(r) for r in providers],
        "timeseries": [dict(r) for r in timeseries],
        "recent": [dict(r) for r in recent],
    }
