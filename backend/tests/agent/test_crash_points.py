"""Kills the process at every save point of a run, on both sides of the commit."""

import asyncio
from contextlib import asynccontextmanager
from uuid import UUID

import pytest

from app.agent.store import RunStore
from tests.agent.harness import EMAIL, chunk, say, tool_results


class Crash(BaseException):
    """Not an Exception, so no handler can tidy up, as when a process is killed."""


async def model(request):
    """Decides from the history alone, as a real model does, so a restart does not confuse it."""
    turn = sum(m.role == "assistant" for m in request.messages)
    if turn:
        tool_results(request)
    return [
        say("", ("search_documents", {"query": "q"}), ("send_email", EMAIL), ("nope", {})),
        say("", ("send_email", {**EMAIL, "to": "second@northwind.example"})),
        say("Done [1]."),
    ][turn]


@pytest.mark.parametrize("side", ["before_commit", "after_commit"])
async def test_run_survives_a_crash_at_every_save_point(h, monkeypatch, side):
    h.retriever.results = {"q": [chunk("fact")]}
    real_lock = RunStore.lock
    saves = crash_at = 0
    crashed = False

    @asynccontextmanager
    async def lock(self, run_id, executor=None):
        nonlocal saves, crashed
        async with real_lock(self, run_id, executor) as tx:
            yield tx
            saves += executor is not None
            crash_now = executor is not None and saves == crash_at
            crashed = crashed or crash_now
            if crash_now and side == "before_commit":
                raise Crash
        if crash_now:
            raise Crash

    monkeypatch.setattr(RunStore, "lock", lock)
    while True:
        crash_at += 1
        saves = 0
        crashed = restarted = False
        await h.pool.execute("DELETE FROM agent_runs")
        service, _ = await h.boot(*[model] * 9)
        run = await service.start_run(h.user_id, "work")
        run_id = UUID(run["id"])
        for _ in range(12):
            if task := service._tasks.get(run_id):
                await asyncio.gather(task, return_exceptions=True)
            if crashed and not restarted:
                restarted = True
                await service.stop()
                service, _ = await h.boot(*[model] * 9)
                continue
            run = await service.get_run(h.user_id, run_id)
            if run["status"] != "awaiting_approval":
                break
            first = run["pending_approval"]["arguments"]["to"] == EMAIL["to"]
            await h.approve(service, run, approve=first)

        assert run["status"] == "completed", (crash_at, run["error"])
        assert [e["recipient"] for e in await h.emails()] == [EMAIL["to"]], crash_at
        assert [(s["type"], s["status"]) for s in run["steps"]] == [
            ("llm", "completed"),
            ("tool", "completed"),
            ("approval", "approved"),
            ("tool", "completed"),
            ("tool", "error"),
            ("llm", "completed"),
            ("approval", "rejected"),
            ("tool", "rejected"),
            ("llm", "completed"),
        ], crash_at
        assert [s["position"] for s in run["steps"]] == list(range(1, 10))
        assert run["tokens_used"] == 30
        events = await h.events(run["id"])
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        await service.stop()
        if not crashed:
            break
    assert crash_at > 10, "every save of an undisturbed run was tried"
