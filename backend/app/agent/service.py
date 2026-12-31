"""Public interface of the agent: starts, resumes, inspects and decides runs."""

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID

import asyncpg

from app.agent.errors import AgentError, Conflict, Expired, NotFound
from app.agent.events import EventBus
from app.agent.executor import RunExecutor
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import Limits, RunState, scrub
from app.agent.store import TERMINAL, RunStore, Superseded, approval_view
from app.config import Settings
from app.gateway.types import ChatMessage, Gateway
from app.rag.types import Retriever

logger = logging.getLogger(__name__)

MAX_TASK_CHARS = 4000
SWEEP_INTERVAL_S = 30.0
# Longer than any quiet period of a healthy run: a model call is bounded by the gateway deadline.
STALLED_AFTER_S = 300.0
# During a deploy the old and the new process overlap, and signals do not cross between them.
_EVENT_POLL_S = 3.0
_MAX_SEQ = 2**31 - 1


class AgentService:
    def __init__(
        self,
        pool: asyncpg.Pool,
        gateway: Gateway,
        retriever: Retriever,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.monotonic,
        sweep_interval_s: float = SWEEP_INTERVAL_S,
    ) -> None:
        self._bus = EventBus()
        self._store = RunStore(pool, self._bus)
        self._gateway = gateway
        self._retriever = retriever
        self._settings = settings
        self._clock = clock
        self._sweep_interval_s = sweep_interval_s
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        self._rerun: set[UUID] = set()
        self._sweeper: asyncio.Task[None] | None = None
        self._stopping = False

    # ---- Lifecycle ----

    async def start(self) -> None:
        """Resume runs the previous process left running and start the expiry sweeper."""
        self._stopping = False
        self._bus.open()
        for run_id in await self._store.interrupted(0):
            self._launch(run_id)
        self._sweeper = asyncio.create_task(self._sweep_forever())

    async def stop(self) -> None:
        """Stop working without ending any run: `start` picks them up from their saved state."""
        self._stopping = True
        self._bus.close()
        tasks = [*self._tasks.values(), *([self._sweeper] if self._sweeper else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # A task cancelled before its first step never reaches its own cleanup.
        self._tasks.clear()
        self._sweeper = None

    async def _sweep_forever(self) -> None:
        while True:
            try:
                await self._expire_overdue()
                for run_id in await self._store.interrupted(STALLED_AFTER_S):
                    if run_id not in self._tasks:
                        self._launch(run_id)
            except Exception:
                logger.exception("Agent sweep failed; it will be retried")
            await asyncio.sleep(self._sweep_interval_s)

    async def _expire_overdue(self, run_ids: list[UUID] | None = None) -> None:
        for run_id in await self._store.overdue(run_ids):
            try:
                async with self._store.lock(run_id) as tx:
                    await tx.expire_if_due()
            except Superseded:
                continue

    def _launch(self, run_id: UUID) -> None:
        """Ensure an executor works on the run, with at most one per run in this process."""
        if self._stopping:
            return
        if run_id in self._tasks:
            # The executor may be just finishing its pause, so ask it to look once more.
            self._rerun.add(run_id)
            return
        self._tasks[run_id] = asyncio.create_task(self._execute(run_id), name=f"run-{run_id}")

    async def _execute(self, run_id: UUID) -> None:
        try:
            while True:
                self._rerun.discard(run_id)
                await RunExecutor(
                    run_id,
                    self._store,
                    self._gateway,
                    self._retriever,
                    self._settings.approval_ttl_seconds,
                    self._clock,
                ).run()
                if run_id not in self._rerun:
                    return
        except Exception:
            # Only reachable when the failure itself could not be saved, such as a lost database.
            # The run stays `running`, and the sweeper resumes it later.
            logger.exception("Run %s was interrupted", run_id)
        finally:
            self._rerun.discard(run_id)
            self._tasks.pop(run_id, None)

    # ---- Requests ----

    async def start_run(self, user_id: UUID, task: str) -> dict[str, Any]:
        task = scrub(task).strip()
        if not task:
            raise AgentError("The task must not be empty.")
        if len(task) > MAX_TASK_CHARS:
            raise AgentError(f"The task must be at most {MAX_TASK_CHARS} characters.")
        state = RunState(
            messages=[
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=task),
            ]
        )
        run_id = await self._store.create(
            user_id, task, Limits.from_settings(self._settings), state
        )
        self._launch(run_id)
        return await self.get_run(user_id, run_id)

    async def get_run(self, user_id: UUID, run_id: UUID) -> dict[str, Any]:
        run = await self._store.get(user_id, run_id)
        if run and run["pending_approval"] and await self._store.overdue([run_id]):
            await self._expire_overdue([run_id])
            run = await self._store.get(user_id, run_id)
        if run is None:
            raise NotFound("Run not found.")
        return run

    async def list_runs(self, user_id: UUID, limit: int = 50) -> list[dict[str, Any]]:
        return await self._store.list_runs(user_id, limit)

    async def decide(
        self, user_id: UUID, approval_id: UUID, approve: bool, reason: str | None = None
    ) -> dict[str, Any]:
        run_id = await self._store.approval_run(user_id, approval_id)
        if run_id is None:
            raise NotFound("Approval not found.")
        try:
            async with self._store.lock(run_id) as tx:
                approval = await tx.decide(user_id, approval_id, approve, reason)
                if approval is None:
                    await tx.expire_if_due()
                    status = await tx.approval_status(approval_id)
        except Superseded:
            raise NotFound("Approval not found.") from None
        if approval is None:
            if status == "expired":
                raise Expired("This approval has expired, so the run was stopped.")
            raise Conflict(f"This approval was already {status}.")
        self._launch(run_id)
        return {"approval": approval_view(approval), "run": await self.get_run(user_id, run_id)}

    async def require_run(self, user_id: UUID, run_id: UUID) -> None:
        if not await self._store.owned(user_id, run_id):
            raise NotFound("Run not found.")

    async def events(
        self, user_id: UUID, run_id: UUID, after_seq: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        """Saved events after `after_seq`, then live ones, until the run ends.

        Each item is `{"seq", "type", "data"}`.
        """
        await self.require_run(user_id, run_id)
        last = max(0, min(after_seq, _MAX_SEQ))
        with self._bus.subscribe(run_id) as signal:
            while True:
                signal.clear()
                # Read the status before the events: once it is terminal, no event can follow.
                status = await self._store.status(run_id)
                for event in await self._store.events_after(run_id, last):
                    last = event["seq"]
                    yield event
                if status is None or status in TERMINAL or self._bus.closed:
                    return
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(signal.wait(), _EVENT_POLL_S)
