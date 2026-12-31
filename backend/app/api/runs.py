"""Agent runs, their live event stream, and approvals."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.errors import AgentError
from app.agent.service import MAX_TASK_CHARS, AgentService
from app.api.deps import get_agent
from app.auth import CurrentUser
from app.limits import ip_limit, llm_limit

HEARTBEAT_S = 15.0

router = APIRouter(prefix="/api", tags=["agent"], dependencies=[Depends(ip_limit)])

Agent = Annotated[AgentService, Depends(get_agent)]


class StartRun(BaseModel):
    task: str = Field(min_length=1, max_length=MAX_TASK_CHARS)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str | None = Field(default=None, max_length=500)


@contextmanager
def _http_errors() -> Iterator[None]:
    try:
        yield
    except AgentError as exc:
        raise HTTPException(exc.status, {"type": exc.type, "message": exc.message}) from exc


@router.post("/runs", status_code=202, dependencies=[Depends(llm_limit)])
async def start_run(body: StartRun, user: CurrentUser, agent: Agent) -> dict[str, Any]:
    with _http_errors():
        return await agent.start_run(user.id, body.task)


@router.get("/runs")
async def list_runs(user: CurrentUser, agent: Agent) -> dict[str, Any]:
    return {"runs": await agent.list_runs(user.id)}


@router.get("/runs/{run_id}")
async def get_run(run_id: UUID, user: CurrentUser, agent: Agent) -> dict[str, Any]:
    with _http_errors():
        return await agent.get_run(user.id, run_id)


@router.get("/runs/{run_id}/events")
async def run_events(
    run_id: UUID,
    user: CurrentUser,
    agent: Agent,
    after: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    with _http_errors():
        await agent.require_run(user.id, run_id)
    if last_event_id and last_event_id.isascii() and last_event_id.isdigit():
        after = int(last_event_id[:12])
    return StreamingResponse(
        sse_frames(agent.events(user.id, run_id, after), HEARTBEAT_S),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/approvals/{approval_id}")
async def decide(
    approval_id: UUID, body: Decision, user: CurrentUser, agent: Agent
) -> dict[str, Any]:
    with _http_errors():
        return await agent.decide(user.id, approval_id, body.decision == "approve", body.reason)


async def sse_frames(
    events: AsyncIterator[dict[str, Any]], heartbeat_s: float
) -> AsyncGenerator[str]:
    """Encode events as SSE, with a comment whenever nothing was sent for `heartbeat_s`."""
    upcoming: asyncio.Future[dict[str, Any]] | None = None
    try:
        while True:
            upcoming = upcoming or asyncio.ensure_future(anext(events))
            # `wait` leaves the pending read running, so a heartbeat never drops an event.
            done, _ = await asyncio.wait({upcoming}, timeout=heartbeat_s)
            if not done:
                yield ": heartbeat\n\n"
                continue
            try:
                event = upcoming.result()
            except StopAsyncIteration:
                return
            upcoming = None
            data = json.dumps(event["data"], ensure_ascii=False, separators=(",", ":"))
            yield f"id: {event['seq']}\nevent: {event['type']}\ndata: {data}\n\n"
    finally:
        # Runs on client disconnect too: ending the read releases the subscription.
        if upcoming is not None and not upcoming.done():
            upcoming.cancel()
            await asyncio.gather(upcoming, return_exceptions=True)
        await events.aclose()
