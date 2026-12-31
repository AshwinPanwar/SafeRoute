"""Request and attempt records. Metadata only: prompts and answers are never stored."""

import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import asyncpg

from app.gateway.types import Usage

logger = logging.getLogger("saferoute.gateway")


@dataclass(slots=True)
class AttemptRecord:
    provider: str
    model: str
    outcome: str = "cancelled"  # what it stays if the caller leaves before a result
    reason: str | None = None  # an ErrorKind or SkipReason value
    latency_ms: int = 0
    first_token_ms: int | None = None
    usage: Usage = field(default_factory=Usage)
    usage_estimated: bool = False
    cost_usd: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "outcome": self.outcome,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
        }


@dataclass(slots=True)
class RequestRecord:
    id: UUID
    user_id: UUID | None
    run_id: UUID | None
    requested_model: str | None
    status: str = "cancelled"
    error_kind: str | None = None
    final: AttemptRecord | None = None
    latency_ms: int = 0
    first_token_ms: int | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)

    @property
    def usage(self) -> Usage:
        """Summed over every attempt, because failed ones are paid for too."""
        return Usage(
            sum(a.usage.tokens_in for a in self.attempts),
            sum(a.usage.tokens_out for a in self.attempts),
        )

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)


async def write_request(pool: asyncpg.Pool | None, record: RequestRecord) -> None:
    usage = record.usage
    final = record.final
    logger.info(
        "llm request",
        extra={
            "llm_request_id": str(record.id),
            "status": record.status,
            "error_kind": record.error_kind,
            "provider": final.provider if final else None,
            "latency_ms": record.latency_ms,
            "attempts": [a.summary() for a in record.attempts],
        },
    )
    if pool is None:
        return
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "INSERT INTO llm_requests (id, user_id, run_id, requested_model, status, error_kind, "
            "final_provider, final_model, latency_ms, first_token_ms, tokens_in, tokens_out, "
            "cost_usd) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, "
            "$13::float8::numeric)",
            record.id,
            record.user_id,
            record.run_id,
            record.requested_model,
            record.status,
            record.error_kind,
            final.provider if final else None,
            final.model if final else None,
            record.latency_ms,
            record.first_token_ms,
            usage.tokens_in,
            usage.tokens_out,
            record.cost_usd,
        )
        await conn.executemany(
            "INSERT INTO provider_attempts (request_id, position, provider, model, outcome, "
            "fallback_reason, latency_ms, first_token_ms, tokens_in, tokens_out, "
            "usage_estimated, cost_usd) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, "
            "$12::float8::numeric)",
            [
                (
                    record.id,
                    position,
                    a.provider,
                    a.model,
                    a.outcome,
                    a.reason,
                    a.latency_ms,
                    a.first_token_ms,
                    a.usage.tokens_in,
                    a.usage.tokens_out,
                    a.usage_estimated,
                    a.cost_usd,
                )
                for position, a in enumerate(record.attempts, start=1)
            ],
        )
