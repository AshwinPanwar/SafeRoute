"""The loop: tools, citations, limits, failures and concurrency."""

import asyncio
from uuid import UUID, uuid4

import pytest

from app.agent import service as service_module
from app.agent.errors import AgentError, NotFound, TooManyRuns
from app.agent.store import MAX_ACTIVE_RUNS_PER_USER
from app.gateway.types import GatewayError
from tests.agent.harness import EMAIL, chunk, hang, say, tool_results


async def test_happy_path_searches_cites_and_records_everything(h):
    returns, shipping, warranty = chunk("30 days"), chunk("2 days", page=4), chunk("1 year")
    h.retriever.results = {"returns": [returns, shipping], "warranty": [shipping, warranty]}
    service, gateway = await h.boot(
        say("", ("search_documents", {"query": "returns"})),
        say("", ("search_documents", {"query": "warranty"})),
        say("Returns take 30 days [1]. Warranty is 1 year [3]. Unknown [9]."),
    )
    run = await service.start_run(h.user_id, "  What are the policies?  ")
    assert run["task"] == "What are the policies?"
    assert run["limits"]["max_steps"] == h.settings.agent_max_steps
    done = await h.until(service, run["id"], "completed")

    # `shipping` keeps label 2 in the second search; `warranty` continues at 3.
    assert "[1]\n" in tool_results(gateway.requests[1])[0][1]
    second = tool_results(gateway.requests[2])[0][1]
    assert "[2]\n" in second and "[3]\n" in second and "[1]\n" not in second
    assert [c["label"] for c in done["citations"]] == [1, 3]
    assert done["citations"][1]["chunk_id"] == str(warranty.chunk_id)
    assert "[9]" not in done["result"]

    assert [(s["position"], s["type"]) for s in done["steps"]] == [
        (1, "llm"), (2, "tool"), (3, "llm"), (4, "tool"), (5, "llm"),
    ]  # fmt: skip
    assert done["tokens_used"] == 30
    assert done["cost_usd"] == pytest.approx(0.003)
    assert all(c.run_id == UUID(run["id"]) and c.allow_reset for c in gateway.contexts)
    assert {c[1] for c in h.retriever.calls} == {h.user_id}

    events = await h.events(run["id"])
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[0]["type"] == "run_started"
    assert events[-1]["type"] == "run_completed"
    assert events[-1]["data"] == {"result": done["result"], "citations": done["citations"]}
    assert events[1] == {
        "seq": 2,
        "type": "llm_status",
        "data": {"type": "trying_provider", "provider": "fake", "model": "fake-1", "attempt": 1},
    }
    assert [e["data"]["step"] for e in events if e["type"] == "step"] == done["steps"]
    assert done["last_event_seq"] == len(events)


async def test_section_is_addressed_by_label_and_shares_the_numbering(h):
    first, after = chunk("clause 1"), chunk("clause 2")
    h.retriever.results = {"q": [first]}
    h.retriever.section = [first, after]
    service, gateway = await h.boot(
        say(
            "",
            ("search_documents", {"query": "q"}),
            ("get_document_section", {"label": 1, "window": 2}),
            ("get_document_section", {"label": 40}),
        ),
        say("See [2]."),
    )
    run = await service.start_run(h.user_id, "read")
    done = await h.until(service, run["id"], "completed")
    results = tool_results(gateway.requests[1])
    assert "clause 2" in results[1][1] and "[2]\n" in results[1][1]
    assert "no passage labelled [40]" in results[2][1]
    assert h.retriever.calls[1] == ("section", h.user_id, first.chunk_id, 2)
    assert done["citations"][0]["chunk_id"] == str(after.chunk_id)


async def test_bad_calls_become_error_results_and_never_an_approval(h):
    service, gateway = await h.boot(
        say(
            "",
            ("delete_everything", {}),
            ("search_documents", {"query": "x", "top_k": 999}),
            ("search_documents", '{"query": "tru'),
            ("send_email", {**EMAIL, "to": "a@northwind.example, b@northwind.example"}),
            ("send_email", {**EMAIL, "cc": "b@northwind.example"}),
            ("send_email", {**EMAIL, "approved": True}),
            ("send_email", '["a@northwind.example"]'),
            ("search_documents", '{"query": "x", "top_k": 1e999}'),
        ),
        say("Could not do it."),
    )
    run = await service.start_run(h.user_id, "break things")
    done = await h.until(service, run["id"], "completed")
    contents = [content for _, content in tool_results(gateway.requests[1])]
    assert all(content.startswith("Error:") for content in contents)
    assert "no tool named 'delete_everything'" in contents[0]
    assert "top_k" in contents[1]
    assert "not a JSON object" in contents[2] and "tru" in contents[2]
    assert "exactly one plain email address" in contents[3]
    assert [s["status"] for s in done["steps"] if s["type"] == "tool"] == ["error"] * 8
    # History must be valid JSON for other providers; the viewer still shows what was sent.
    assert gateway.requests[1].messages[2].tool_calls[2].arguments == "{}"
    assert done["steps"][0]["output"]["tool_calls"][2]["arguments"] == '{"query": "tru'
    assert await h.pool.fetchval("SELECT count(*) FROM approvals") == 0


async def test_deeply_nested_arguments_are_returned_to_the_model(h):
    nested = '{"query": ' + "[" * 3000 + "]" * 3000 + "}"
    service, gateway = await h.boot(say("", ("search_documents", nested)), say("Could not do it."))
    run = await service.start_run(h.user_id, "break things")
    await h.until(service, run["id"], "completed")
    [(_, content)] = tool_results(gateway.requests[1])
    assert "not a JSON object" in content


async def test_calls_beyond_the_per_turn_cap_get_an_error_result(h):
    service, gateway = await h.boot(
        say("", *[("search_documents", {"query": "q"})] * 10), say("ok")
    )
    run = await service.start_run(h.user_id, "many")
    await h.until(service, run["id"], "completed")
    results = tool_results(gateway.requests[1])
    assert [c.startswith("Error:") for _, c in results] == [False] * 8 + [True] * 2
    assert len(h.retriever.calls) == 8


async def test_retriever_failure_is_reported_to_the_model_without_details(h):
    h.retriever.error = RuntimeError("password=hunter2")
    service, gateway = await h.boot(
        say("", ("search_documents", {"query": "q"})), say("Search is down.")
    )
    run = await service.start_run(h.user_id, "search")
    done = await h.until(service, run["id"], "completed")
    assert "temporarily unavailable" in tool_results(gateway.requests[1])[0][1]
    assert "hunter2" not in str(done)


async def test_text_postgres_cannot_store_does_not_break_a_run(h):
    h.retriever.results = {"q": [chunk("a\x00b\ud800c")]}
    service, _ = await h.boot(
        say("", ("search_documents", '{"query": "q\\u0000"}')), say("fine\x00 [1]")
    )
    run = await service.start_run(h.user_id, "nul\x00 task")
    done = await h.until(service, run["id"], "completed")
    assert done["result"] == "fine [1]"


# ---- Limits ----


async def test_last_turn_asks_for_an_answer_without_tools(h):
    h.settings.agent_max_steps = 2
    service, gateway = await h.boot(
        say("", ("search_documents", {"query": "q"})), say("Best effort.")
    )
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "completed")
    assert done["result"] == "Best effort."
    assert [r.tool_choice for r in gateway.requests] == ["auto", "none"]
    assert "last turn" in gateway.requests[1].messages[-1].content


async def test_step_limit_fails_when_the_last_turn_has_no_answer(h):
    h.settings.agent_max_steps = 1
    service, gateway = await h.boot(say("", ("send_email", EMAIL)))
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "failed")
    assert "Step limit" in done["error"]
    assert await h.pool.fetchval("SELECT count(*) FROM approvals") == 0
    assert (await h.events(run["id"]))[-1]["type"] == "run_failed"


@pytest.mark.parametrize(
    ("setting", "value", "turn", "message"),
    [
        ("agent_max_tokens", 5000, {"tokens": 5000}, "Token limit"),
        ("agent_max_tokens", 5000, {"tokens": 4500}, "next model call would exceed"),
        ("agent_max_cost_usd", 0.01, {"cost": 0.01}, "Cost limit"),
    ],
)
async def test_spending_limits_stop_before_the_next_model_call(h, setting, value, turn, message):
    setattr(h.settings, setting, value)
    # The failing call executes no tool, so only the check before the model call can stop it.
    service, gateway = await h.boot(say("", ("nope", {}), **turn))
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "failed")
    assert message in done["error"]
    assert len(gateway.requests) == 1
    assert done["steps"][0]["output"]["tokens"] == done["tokens_used"]


async def test_limits_are_fixed_when_the_run_starts(h):
    service, _ = await h.boot(say("", ("send_email", EMAIL)))
    run = await h.paused(service)
    await service.stop()
    h.settings.agent_max_steps = 1
    service, gateway = await h.boot(say("Sent."))
    await h.approve(service, run)
    done = await h.until(service, run["id"], "completed")
    assert done["limits"] == run["limits"]
    assert gateway.requests[0].tool_choice == "auto"


@pytest.mark.parametrize("where", ["model", "tool"])
async def test_time_limit_interrupts_a_hung_call(h, where):
    h.settings.agent_max_active_seconds = 0.3
    if where == "tool":
        h.retriever.search = lambda *_, **__: hang(None)
        turns = [say("", ("search_documents", {"query": "q"}))]
    else:
        turns = [hang]
    service, gateway = await h.boot(*turns)
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "failed")
    assert "Time limit" in done["error"]
    assert done["active_ms"] >= 300
    assert gateway.cancelled == (where == "model")


async def test_waiting_for_approval_does_not_use_active_time(h):
    now = 0.0
    service, _ = await h.boot(say("", ("send_email", EMAIL)), say("Sent."), clock=lambda: now)
    run = await h.paused(service)
    now += 100_000
    await h.approve(service, run)
    done = await h.until(service, run["id"], "completed")
    assert done["active_ms"] == 0


# ---- Failures ----


async def test_gateway_failure_fails_the_run_with_its_message(h):
    service, _ = await h.boot(GatewayError("unavailable", "All providers failed.", status=503))
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "failed")
    assert done["error"] == "The model call failed: All providers failed."
    events = await h.events(run["id"])
    assert events[-1]["type"] == "run_failed"
    assert events[-1]["data"] == {"error": done["error"]}


async def test_unexpected_errors_fail_the_run_without_leaking(h):
    service, _ = await h.boot(RuntimeError("secret detail"))
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "failed")
    assert "internal error" in done["error"] and "secret" not in str(done)


@pytest.mark.parametrize(
    ("turn", "status", "expected"),
    [
        (say("  "), "failed", "empty answer"),
        (say("x", finish_reason="content_filter"), "failed", "content filter"),
        (say("Partial", finish_reason="length"), "completed", "cut off"),
    ],
)
async def test_unusual_endings_are_explicit(h, turn, status, expected):
    service, _ = await h.boot(turn)
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], status)
    assert expected in (done["error"] or done["result"])


# ---- Requests ----


async def test_task_must_be_present_and_bounded(h):
    service, _ = await h.boot()
    for task in ("   ", "x" * (service_module.MAX_TASK_CHARS + 1)):
        with pytest.raises(AgentError):
            await service.start_run(h.user_id, task)
    assert await service.list_runs(h.user_id) == []


async def test_active_runs_are_capped_per_user_even_when_started_together(h):
    service, _ = await h.boot(*[hang] * (MAX_ACTIVE_RUNS_PER_USER + 1))
    started = await asyncio.gather(
        *(service.start_run(h.user_id, "w") for _ in range(MAX_ACTIVE_RUNS_PER_USER + 3)),
        return_exceptions=True,
    )
    assert sum(isinstance(r, TooManyRuns) for r in started) == 3
    assert len(await service.list_runs(h.user_id)) == MAX_ACTIVE_RUNS_PER_USER
    other = await h.pool.fetchval("INSERT INTO users DEFAULT VALUES RETURNING id")
    assert (await service.start_run(other, "w"))["status"] == "running"


async def test_other_users_cannot_see_a_run(h):
    service, _ = await h.boot(say("hi"))
    run = await service.start_run(h.user_id, "work")
    run_id = UUID(run["id"])
    with pytest.raises(NotFound):
        await service.get_run(uuid4(), run_id)
    with pytest.raises(NotFound):
        await anext(service.events(uuid4(), run_id, 0))
    assert await service.list_runs(uuid4()) == []
