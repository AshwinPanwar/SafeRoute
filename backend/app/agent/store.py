"""Persistence for agent runs.

Every change goes through `RunStore.lock`, which holds the run's row lock for one transaction.
That makes event numbers sequential in commit order, and keeps a step, its events and the new
state together: either all of them are saved or none are.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import asyncpg

from app.agent.errors import TooManyRuns
from app.agent.events import EventBus
from app.agent.state import Limits, RunState, scrub

TERMINAL = frozenset({"completed", "failed", "expired"})
MAX_ACTIVE_RUNS_PER_USER = 5

_SUMMARY = (
    "id, task, status, error, tokens_used, cost_usd::float8 AS cost_usd, active_ms, "
    "created_at, updated_at"
)
_STEP = "position, type, name, input, output, status, latency_ms, created_at"


# What the run's model calls came to, including any that never completed and so were never reported
# to the executor. The gateway records those too.
_RECORDED_TOKENS = """
    (SELECT coalesce(sum(tokens_in + tokens_out), 0)::int FROM llm_requests WHERE run_id = $1)
"""
_RECORDED_COST = "(SELECT coalesce(sum(cost_usd), 0) FROM llm_requests WHERE run_id = $1)"
_RELEASED = "released"


class Superseded(Exception):
    """The run is gone, no longer running, or was claimed by another executor."""


def _json(record: asyncpg.Record) -> dict[str, Any]:
    return {
        key: str(value)
        if isinstance(value, UUID)
        else value.isoformat()
        if isinstance(value, datetime)
        else value
        for key, value in record.items()
    }


def approval_view(row: asyncpg.Record) -> dict[str, Any]:
    view = _json(row)
    keys = ("id", "run_id", "tool", "arguments", "status", "reason", "expires_at", "decided_at")
    return {key: view[key] for key in keys}


class RunTx:
    """Writes to one locked run."""

    def __init__(self, conn: asyncpg.Connection, run_id: UUID, status: str) -> None:
        self.conn = conn
        self.run_id = run_id
        self.status = status

    async def event(self, type_: str, data: dict[str, Any]) -> None:
        await self.conn.execute(
            "INSERT INTO agent_events (run_id, seq, type, data) "
            "SELECT $1, coalesce(max(seq), 0) + 1, $2, $3 FROM agent_events WHERE run_id = $1",
            self.run_id,
            type_,
            scrub(data),
        )

    async def step(
        self,
        type_: str,
        name: str | None,
        *,
        input: dict[str, Any] | None,
        output: dict[str, Any],
        status: str = "completed",
        latency_ms: int | None = None,
    ) -> None:
        row = await self.conn.fetchrow(
            "INSERT INTO agent_steps (run_id, position, type, name, input, output, status, "
            "latency_ms) SELECT $1, coalesce(max(position), 0) + 1, $2, $3, $4, $5, $6, $7 "
            f"FROM agent_steps WHERE run_id = $1 RETURNING {_STEP}",
            self.run_id,
            type_,
            scrub(name),
            scrub(input),
            scrub(output),
            status,
            latency_ms,
        )
        await self.event("step", {"step": _json(row)})

    async def save_state(self, state: RunState) -> None:
        await self.conn.execute(
            "UPDATE agent_runs SET state = $2 WHERE id = $1",
            self.run_id,
            scrub(state.model_dump(mode="json")),
        )

    async def save_usage(self, tokens: int, cost_usd: float, active_ms: int) -> None:
        await self.conn.execute(
            f"UPDATE agent_runs SET tokens_used = GREATEST($2, {_RECORDED_TOKENS}), "
            f"cost_usd = GREATEST($3::float8::numeric, {_RECORDED_COST}), active_ms = $4 "
            "WHERE id = $1",
            self.run_id,
            tokens,
            cost_usd,
            active_ms,
        )

    async def set_status(self, status: str) -> None:
        self.status = status
        await self.conn.execute(
            "UPDATE agent_runs SET status = $2 WHERE id = $1", self.run_id, status
        )

    async def complete(self, result: str, citations: list[dict[str, Any]]) -> None:
        result, citations = scrub(result), scrub(citations)
        await self.set_status("completed")
        await self.conn.execute(
            "UPDATE agent_runs SET result = $2, citations = $3 WHERE id = $1",
            self.run_id,
            result,
            citations,
        )
        await self.event("run_completed", {"result": result, "citations": citations})

    async def fail(self, error: str) -> None:
        error = scrub(error)
        await self.set_status("failed")
        await self.conn.execute(
            "UPDATE agent_runs SET error = $2 WHERE id = $1", self.run_id, error
        )
        await self.event("run_failed", {"error": error})

    async def approval(self, tool_call_id: str) -> asyncpg.Record | None:
        return await self.conn.fetchrow(
            "SELECT * FROM approvals WHERE run_id = $1 AND tool_call_id = $2",
            self.run_id,
            tool_call_id,
        )

    async def approval_status(self, approval_id: UUID) -> str:
        return await self.conn.fetchval("SELECT status FROM approvals WHERE id = $1", approval_id)

    async def decide(
        self, user_id: UUID, approval_id: UUID, approve: bool, reason: str | None
    ) -> asyncpg.Record | None:
        """Decide a pending approval once. Returns None if it is no longer open to this user."""
        row = await self.conn.fetchrow(
            "UPDATE approvals a SET status = $3, reason = $4, decided_by = $2, "
            "decided_at = clock_timestamp() FROM agent_runs r "
            "WHERE a.id = $1 AND a.status = 'pending' AND a.expires_at > clock_timestamp() "
            "AND r.id = a.run_id AND r.user_id = $2 AND r.status = 'awaiting_approval' "
            "RETURNING a.*",
            approval_id,
            user_id,
            "approved" if approve else "rejected",
            scrub(reason),
        )
        if row is None:
            return None
        await self.set_status("running")
        await self.event("approval_decided", {"approval": approval_view(row)})
        await self.step(
            "approval",
            row["tool"],
            input=row["arguments"],
            output={"decision": row["status"], "reason": row["reason"]},
            status=row["status"],
            latency_ms=round((row["decided_at"] - row["created_at"]).total_seconds() * 1000),
        )
        return row

    async def request_approval(
        self, tool: str, tool_call_id: str, arguments: dict[str, Any], ttl_seconds: int
    ) -> None:
        row = await self.conn.fetchrow(
            "INSERT INTO approvals (run_id, tool, tool_call_id, arguments, idempotency_key, "
            "expires_at) VALUES ($1, $2, $3, $4, $5, "
            "clock_timestamp() + make_interval(secs => $6)) RETURNING *",
            self.run_id,
            tool,
            tool_call_id,
            scrub(arguments),
            f"{self.run_id}:{tool_call_id}",
            float(ttl_seconds),
        )
        await self.set_status("awaiting_approval")
        await self.event("approval_requested", {"approval": approval_view(row)})

    async def expire_if_due(self) -> bool:
        """Expire the run if the approval it waits for has run out of time."""
        if self.status != "awaiting_approval":
            return False
        expired = await self.conn.fetchval(
            "UPDATE approvals SET status = 'expired' WHERE run_id = $1 AND status = 'pending' "
            "AND expires_at <= clock_timestamp() RETURNING id",
            self.run_id,
        )
        if expired is None:
            return False
        await self.set_status("expired")
        await self.event("run_expired", {})
        return True


class RunStore:
    def __init__(self, pool: asyncpg.Pool, bus: EventBus) -> None:
        self._pool = pool
        self._bus = bus

    @asynccontextmanager
    async def lock(self, run_id: UUID, executor: str | None = None) -> AsyncIterator[RunTx]:
        """Lock the run. With `executor`, also require that it still owns a running run."""
        try:
            async with self._pool.acquire() as conn, conn.transaction():
                row = await conn.fetchrow(
                    "SELECT status, state->>'executor' AS executor FROM agent_runs "
                    "WHERE id = $1 FOR NO KEY UPDATE",
                    run_id,
                )
                if row is None:
                    raise Superseded
                if executor and (row["status"] != "running" or row["executor"] != executor):
                    raise Superseded
                yield RunTx(conn, run_id, row["status"])
                await conn.execute(
                    "UPDATE agent_runs SET updated_at = clock_timestamp() WHERE id = $1", run_id
                )
        finally:
            # In `finally` so that a cancellation arriving just after the commit cannot lose it.
            self._bus.notify(run_id)

    async def create(self, user_id: UUID, task: str, limits: Limits, state: RunState) -> UUID:
        async with self._pool.acquire() as conn, conn.transaction():
            # Locking the user makes the count and the insert atomic.
            await conn.execute("SELECT 1 FROM users WHERE id = $1 FOR NO KEY UPDATE", user_id)
            active = await conn.fetchval(
                "SELECT count(*) FROM agent_runs WHERE user_id = $1 "
                "AND status IN ('running', 'awaiting_approval')",
                user_id,
            )
            if active >= MAX_ACTIVE_RUNS_PER_USER:
                raise TooManyRuns(
                    f"You already have {active} active runs. Wait for one to finish, or decide "
                    "a pending approval."
                )
            run_id = await conn.fetchval(
                "INSERT INTO agent_runs (user_id, task, limits, state) VALUES ($1, $2, $3, $4) "
                "RETURNING id",
                user_id,
                task,
                limits.model_dump(),
                state.model_dump(mode="json"),
            )
            await RunTx(conn, run_id, "running").event("run_started", {"task": task})
            return run_id

    async def claim(self, run_id: UUID) -> tuple[str, asyncpg.Record]:
        """Take ownership of a running run. Any earlier executor can no longer save."""
        token = uuid4().hex
        row = await self._pool.fetchrow(
            "UPDATE agent_runs SET state = jsonb_set(state, '{executor}', to_jsonb($2::text)), "
            f"tokens_used = GREATEST(tokens_used, {_RECORDED_TOKENS}), "
            f"cost_usd = GREATEST(cost_usd, {_RECORDED_COST}), "
            "updated_at = clock_timestamp() WHERE id = $1 AND status = 'running' "
            "RETURNING user_id, state, limits, tokens_used, cost_usd::float8 AS cost_usd, "
            "active_ms",
            run_id,
            token,
        )
        if row is None:
            raise Superseded
        return token, row

    async def release(self, run_id: UUID, executor: str, active_ms: int) -> None:
        """Give up a running run, so that another process can continue it without waiting."""
        await self._pool.execute(
            "UPDATE agent_runs SET state = jsonb_set(state, '{executor}', to_jsonb($3::text)), "
            "active_ms = $4 WHERE id = $1 AND status = 'running' AND state->>'executor' = $2",
            run_id,
            executor,
            _RELEASED,
            active_ms,
        )

    async def owned(self, user_id: UUID, run_id: UUID) -> bool:
        return await self._pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM agent_runs WHERE id = $1 AND user_id = $2)",
            run_id,
            user_id,
        )

    async def get(self, user_id: UUID, run_id: UUID) -> dict[str, Any] | None:
        """One consistent snapshot, so events after `last_event_seq` are exactly what is missing."""
        async with (
            self._pool.acquire() as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            run = await conn.fetchrow(
                f"SELECT {_SUMMARY}, result, citations, limits FROM agent_runs "
                "WHERE id = $1 AND user_id = $2",
                run_id,
                user_id,
            )
            if run is None:
                return None
            steps = await conn.fetch(
                f"SELECT {_STEP} FROM agent_steps WHERE run_id = $1 ORDER BY position", run_id
            )
            pending = await conn.fetchrow(
                "SELECT * FROM approvals WHERE run_id = $1 AND status = 'pending'", run_id
            )
            last_seq = await conn.fetchval(
                "SELECT coalesce(max(seq), 0) FROM agent_events WHERE run_id = $1", run_id
            )
        return {
            **_json(run),
            "steps": [_json(step) for step in steps],
            "pending_approval": approval_view(pending) if pending else None,
            "last_event_seq": last_seq,
        }

    async def list_runs(self, user_id: UUID, limit: int) -> list[dict[str, Any]]:
        rows = await self._pool.fetch(
            f"SELECT {_SUMMARY} FROM agent_runs WHERE user_id = $1 "
            "ORDER BY created_at DESC, id LIMIT $2",
            user_id,
            limit,
        )
        return [_json(row) for row in rows]

    async def status(self, run_id: UUID) -> str | None:
        return await self._pool.fetchval("SELECT status FROM agent_runs WHERE id = $1", run_id)

    async def events_after(self, run_id: UUID, seq: int) -> list[dict[str, Any]]:
        rows = await self._pool.fetch(
            "SELECT seq, type, data FROM agent_events WHERE run_id = $1 AND seq > $2 ORDER BY seq",
            run_id,
            seq,
        )
        return [dict(row) for row in rows]

    async def interrupted(self, idle_seconds: float) -> list[UUID]:
        """Runs marked running that were released, or that nothing touched for `idle_seconds`."""
        rows = await self._pool.fetch(
            "SELECT id FROM agent_runs WHERE status = 'running' "
            "AND (updated_at <= clock_timestamp() - make_interval(secs => $1) "
            "OR state->>'executor' = $2) ORDER BY created_at",
            float(idle_seconds),
            _RELEASED,
        )
        return [row["id"] for row in rows]

    async def overdue(self, run_ids: list[UUID] | None = None) -> list[UUID]:
        """Runs whose pending approval has expired, optionally limited to `run_ids`."""
        rows = await self._pool.fetch(
            "SELECT run_id FROM approvals WHERE status = 'pending' "
            "AND expires_at <= clock_timestamp() AND ($1::uuid[] IS NULL OR run_id = ANY($1))",
            run_ids,
        )
        return [row["run_id"] for row in rows]

    async def approval_run(self, user_id: UUID, approval_id: UUID) -> UUID | None:
        return await self._pool.fetchval(
            "SELECT a.run_id FROM approvals a JOIN agent_runs r ON r.id = a.run_id "
            "WHERE a.id = $1 AND r.user_id = $2",
            approval_id,
            user_id,
        )
