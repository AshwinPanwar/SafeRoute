"""Scripted model and retriever, and helpers to drive real AgentService instances."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from app.agent.service import AgentService
from app.gateway.types import (
    CallContext,
    ChatRequest,
    Completion,
    GatewayEvent,
    StatusEvent,
    TextDelta,
    ToolCall,
    Usage,
)
from app.rag.types import RetrievalResult, RetrievedChunk

Turn = Completion | Exception | Callable[[ChatRequest], Awaitable[Completion]]


def say(text: str, *calls: tuple[str, Any], tokens: int = 10, cost: float = 0.001, **over: Any):
    """A model turn. Every call reuses the id "dup", as some real models do."""
    return Completion(
        request_id=uuid4(),
        provider="fake",
        model="fake-1",
        text=text,
        tool_calls=[
            ToolCall(id="dup", name=name, arguments=a if isinstance(a, str) else json.dumps(a))
            for name, a in calls
        ],
        finish_reason=over.get("finish_reason", "tool_calls" if calls else "stop"),
        usage=Usage(tokens, 0),
        cost_usd=cost,
        total_tokens=tokens,
    )


async def hang(_: ChatRequest) -> Completion:
    await asyncio.Event().wait()
    raise AssertionError("unreachable")


class ScriptedGateway:
    """Plays its turns in order. Running out of turns fails the run, so extra calls are caught."""

    def __init__(self, *turns: Turn) -> None:
        self.turns = list(turns)
        self.requests: list[ChatRequest] = []
        self.contexts: list[CallContext] = []
        self.cancelled = 0

    async def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[GatewayEvent]:
        self.requests.append(request)
        self.contexts.append(ctx)
        turn = self.turns.pop(0)
        yield StatusEvent("trying_provider", {"provider": "fake", "model": "fake-1", "attempt": 1})
        if isinstance(turn, Exception):
            raise turn
        if not isinstance(turn, Completion):
            try:
                turn = await turn(request)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        yield TextDelta(turn.text)
        yield turn

    async def complete(self, request: ChatRequest, ctx: CallContext) -> Completion:
        raise AssertionError("the agent streams, so that status events reach the user")


def chunk(text: str, filename: str = "handbook.md", **over: Any) -> RetrievedChunk:
    values = {
        "chunk_id": uuid4(),
        "document_id": uuid4(),
        "filename": filename,
        "text": text,
        "char_start": 0,
        "char_end": len(text),
        "score": 1.0,
    }
    return RetrievedChunk(**{**values, **over})


@dataclass
class ScriptedRetriever:
    results: dict[str, list[RetrievedChunk]] = field(default_factory=dict)
    section: list[RetrievedChunk] = field(default_factory=list)
    calls: list[tuple] = field(default_factory=list)
    error: Exception | None = None

    async def search(self, user_id: UUID, query: str, *, mode="hybrid", top_k=None, **_):
        self.calls.append(("search", user_id, query))
        if self.error:
            raise self.error
        return RetrievalResult(mode=mode, chunks=self.results.get(query, []))

    async def get_section(self, user_id, document_id, chunk_id, *, window=1):
        self.calls.append(("section", user_id, chunk_id, window))
        return self.section


EMAIL = {"to": "ops@northwind.example", "subject": "Refund policy", "body": "30 days."}


class Harness:
    """One database, one user, and as many service instances ("processes") as a test starts."""

    def __init__(self, pool, settings, user_id) -> None:
        self.pool, self.settings, self.user_id = pool, settings, user_id
        self.retriever = ScriptedRetriever()
        self.services: list[AgentService] = []

    async def boot(self, *turns: Turn, **options: Any) -> tuple[AgentService, ScriptedGateway]:
        gateway = ScriptedGateway(*turns)
        service = AgentService(self.pool, gateway, self.retriever, self.settings, **options)
        self.services.append(service)
        await service.start()
        return service, gateway

    async def until(self, service: AgentService, run_id: str, *statuses: str) -> dict[str, Any]:
        """Wait for a status, using the event stream rather than sleeping."""

        async def wait() -> dict[str, Any]:
            run = await service.get_run(self.user_id, UUID(run_id))
            if run["status"] in statuses:
                return run
            async for _ in service.events(self.user_id, UUID(run_id), run["last_event_seq"]):
                run = await service.get_run(self.user_id, UUID(run_id))
                if run["status"] in statuses:
                    return run
            return await service.get_run(self.user_id, UUID(run_id))

        run = await asyncio.wait_for(wait(), 10)
        assert run["status"] in statuses, run["error"]
        return run

    async def paused(self, service: AgentService, task: str = "Email the policy") -> dict[str, Any]:
        run = await service.start_run(self.user_id, task)
        return await self.until(service, run["id"], "awaiting_approval")

    async def approve(self, service: AgentService, run: dict, approve: bool = True, reason=None):
        approval_id = UUID(run["pending_approval"]["id"])
        return await service.decide(self.user_id, approval_id, approve, reason)

    async def emails(self) -> list[dict[str, Any]]:
        rows = await self.pool.fetch("SELECT recipient, subject, body FROM simulated_emails")
        return [dict(row) for row in rows]

    async def events(self, run_id: str) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            "SELECT seq, type, data FROM agent_events WHERE run_id = $1 ORDER BY seq", UUID(run_id)
        )
        return [dict(row) for row in rows]


def tool_results(request: ChatRequest) -> list[tuple[str, str]]:
    """(tool name, content) of each result after the last assistant message, checking pairing."""
    index = max(i for i, m in enumerate(request.messages) if m.role == "assistant")
    results = [m for m in request.messages[index + 1 :] if m.role == "tool"]
    assert [m.tool_call_id for m in results] == [
        c.id for c in request.messages[index].tool_calls
    ], "each call needs exactly one result, in order"
    return [(m.name, m.content) for m in results]
