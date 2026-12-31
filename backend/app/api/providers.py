"""Provider health, and the control that makes the mock provider fail."""

from typing import Annotated, Any

import asyncpg
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.deps import get_failures, get_gateway, get_pool
from app.auth import CurrentUser
from app.gateway.providers.mock import FAILING_PROVIDER, FailureMode, FailureStore
from app.gateway.service import GatewayService

router = APIRouter(prefix="/api/providers", tags=["providers"])

# Success rate ignores outcomes that say nothing about the provider: cancelled calls, invalid or
# oversized requests, and attempts cut off by the request's own deadline.
_LAST_24H = """
SELECT provider,
       count(*) AS requests,
       count(*) FILTER (WHERE outcome = 'succeeded') AS succeeded,
       count(*) FILTER (WHERE outcome = 'failed' AND fallback_reason NOT IN
           ('bad_request', 'context_length', 'deadline')) AS faults,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)
           FILTER (WHERE outcome = 'succeeded') AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
           FILTER (WHERE outcome = 'succeeded') AS p95_ms
FROM provider_attempts
WHERE created_at >= now() - interval '24 hours' AND outcome <> 'skipped'
GROUP BY provider
"""


class FailureRequest(BaseModel):
    mode: FailureMode


@router.get("/health")
async def provider_health(
    user: CurrentUser,
    gateway: Annotated[GatewayService, Depends(get_gateway)],
    failures: Annotated[FailureStore, Depends(get_failures)],
    pool: Annotated[asyncpg.Pool, Depends(get_pool)],
) -> dict[str, Any]:
    """Breaker, cooldown and budget state is live. The 24-hour figures cover all users, except
    that the failing mock's live state belongs to the caller alone."""
    providers = await gateway.health(user.id)
    history = {row["provider"]: row for row in await pool.fetch(_LAST_24H)}
    for provider in providers:
        provider |= _history(history.get(provider["name"]))
    can_fail = any(p["name"] == FAILING_PROVIDER for p in providers)
    return {"providers": providers, "mock_failure": failures.get(user.id) if can_fail else None}


def _history(row: asyncpg.Record | None) -> dict[str, Any]:
    if row is None:
        return {"p50_ms": None, "p95_ms": None, "requests_24h": 0, "success_rate_24h": None}
    judged = row["succeeded"] + row["faults"]
    return {
        "p50_ms": row["p50_ms"],
        "p95_ms": row["p95_ms"],
        "requests_24h": row["requests"],
        "success_rate_24h": row["succeeded"] / judged if judged else None,
    }


@router.post("/mock/failure")
async def set_mock_failure(
    body: FailureRequest,
    user: CurrentUser,
    gateway: Annotated[GatewayService, Depends(get_gateway)],
    failures: Annotated[FailureStore, Depends(get_failures)],
) -> dict[str, str]:
    """Affects only this user's requests, and only the mock provider."""
    failures.set(user.id, body.mode)
    await gateway.reset_provider(FAILING_PROVIDER, user.id)
    return {"mode": body.mode}
