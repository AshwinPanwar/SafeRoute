"""The agent with the real gateway, retrieval and ingestion. Only the model is simulated."""

import asyncio
from uuid import UUID

import pytest

from app.agent.service import AgentService
from app.gateway.providers.mock import FailureStore, MockAdapter
from app.gateway.service import GatewayService
from app.gateway.types import ProviderChunk
from app.rag.embeddings import build_embedder
from app.rag.ingestion import IngestionService
from app.rag.service import RetrievalService
from tests.agent.harness import say


async def _no_delay(_: float) -> None:
    await asyncio.sleep(0)


@pytest.fixture
async def modules(h):
    embedder = build_embedder(h.settings)
    ingestion = IngestionService(h.pool, embedder, h.settings)
    await ingestion.start()
    document = await ingestion.submit(
        h.user_id,
        "returns.md",
        "text/markdown",
        b"# Returns\n\nReturns are accepted for 30 days.\n",
    )
    async with asyncio.timeout(10):
        while await h.pool.fetchval(  # noqa: ASYNC110 - the worker offers no signal
            "SELECT status IN ('queued', 'processing') FROM documents WHERE id = $1",
            UUID(str(document["id"])),
        ):
            await asyncio.sleep(0.01)
    failures = FailureStore()
    adapters = [
        MockAdapter(name, failures=failures, sleep=_no_delay)
        for name in ("mock-primary", "mock-backup")
    ]
    gateway = GatewayService(h.settings, adapters, h.pool)
    service = AgentService(
        h.pool, gateway, RetrievalService(h.pool, embedder, h.settings), h.settings
    )
    h.services.append(service)
    await service.start()
    yield service, failures
    await service.stop()
    await gateway.aclose()
    await ingestion.stop()


async def test_search_failover_approval_and_citation(h, modules):
    service, failures = modules
    failures.set(h.user_id, "server_error")
    h.settings.agent_max_steps = 3  # the answer comes on the final, tool-free turn
    run = await service.start_run(
        h.user_id, "Find the returns policy and email it to ops@northwind.example"
    )
    run = await h.until(service, run["id"], "awaiting_approval")
    assert run["pending_approval"]["arguments"]["to"] == "ops@northwind.example"
    assert "30 days" in run["pending_approval"]["arguments"]["body"]
    await h.approve(service, run)
    done = await h.until(service, run["id"], "completed")

    assert [e["recipient"] for e in await h.emails()] == ["ops@northwind.example"]
    assert "approved and sent" in done["result"]
    assert [c["filename"] for c in done["citations"]] == ["returns.md"]
    statuses = [e["data"] for e in await h.events(run["id"]) if e["type"] == "llm_status"]
    switch = next(s for s in statuses if s["type"] == "switching_provider")
    assert (switch["from"], switch["to"]) == ("mock-primary", "mock-backup")
    logged = await h.pool.fetch("SELECT run_id, final_provider FROM llm_requests")
    assert {tuple(r) for r in logged} == {(UUID(run["id"]), "mock-backup")}
    assert len(logged) == 3


class Expensive:
    """Produces output that is paid for, then goes silent."""

    name, model, context_window = "openai", "gpt-4o", 1_000_000

    def __init__(self) -> None:
        self.silent = asyncio.Event()

    async def stream(self, request, ctx):
        yield ProviderChunk(text="word " * 2000)
        self.silent.set()
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        return None


async def recorded(h, run_id) -> tuple[int, float]:
    row = await h.pool.fetchrow(
        "SELECT sum(tokens_in + tokens_out), sum(cost_usd)::float8 FROM llm_requests "
        "WHERE run_id = $1",
        UUID(run_id),
    )
    return tuple(row)


async def test_a_call_cut_off_by_the_time_limit_is_charged_to_the_run(h):
    h.settings.agent_max_active_seconds = 0.2
    service = AgentService(
        h.pool, GatewayService(h.settings, [Expensive()], h.pool), h.retriever, h.settings
    )
    h.services.append(service)
    await service.start()
    run = await service.start_run(h.user_id, "work")
    run = await h.until(service, run["id"], "failed")
    assert "Time limit" in run["error"]
    assert run["cost_usd"] > 0.02
    assert (run["tokens_used"], run["cost_usd"]) == await recorded(h, run["id"])


async def test_a_call_cut_off_by_a_restart_counts_towards_the_resumed_run(h):
    adapter = Expensive()
    first = AgentService(
        h.pool, GatewayService(h.settings, [adapter], h.pool), h.retriever, h.settings
    )
    await first.start()
    run = await first.start_run(h.user_id, "work")
    await adapter.silent.wait()
    await first.stop()

    second, _ = await h.boot(say("Done.", tokens=10, cost=0.001))
    done = await h.until(second, run["id"], "completed")
    tokens, cost = await recorded(h, run["id"])
    assert tokens > 2000
    assert (done["tokens_used"], done["cost_usd"]) == (tokens + 10, pytest.approx(cost + 0.001))
