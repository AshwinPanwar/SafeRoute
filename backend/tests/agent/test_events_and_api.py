"""Event replay and streaming, the HTTP routes, and argument validation."""

import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.agent.tools import TOOL_SPECS, TOOLS, SendEmailArgs, ToolInputError, validate
from app.api.runs import router, sse_frames
from app.auth import create_token
from app.errors import install_error_handlers
from tests.agent.harness import EMAIL, hang, say


async def collect(service, h, run_id, after=0):
    return [e async for e in service.events(h.user_id, UUID(run_id), after)]


async def test_streams_opened_at_any_time_see_each_event_exactly_once(h):
    turns = [say("", ("nope", {})) for _ in range(6)]
    service, _ = await h.boot(*turns, say("Done."))
    run = await service.start_run(h.user_id, "work")
    watchers = []
    async for event in service.events(h.user_id, UUID(run["id"]), 0):
        # One subscriber joins at every event, each resuming from there while more are written.
        watchers.append(
            (event["seq"], asyncio.create_task(collect(service, h, run["id"], event["seq"])))
        )
    total = watchers[-1][0]
    assert total > 15
    for joined, task in watchers:
        events = await asyncio.wait_for(task, 5)
        assert [e["seq"] for e in events] == list(range(joined + 1, total + 1))
    assert service._bus.subscriber_count == 0


async def test_finished_runs_replay_and_close(h):
    service, _ = await h.boot(say("Done."))
    run = await service.start_run(h.user_id, "work")
    done = await h.until(service, run["id"], "completed")
    replay = await asyncio.wait_for(collect(service, h, run["id"]), 5)
    assert replay == await h.events(run["id"])
    assert await asyncio.wait_for(collect(service, h, run["id"], done["last_event_seq"]), 5) == []


async def test_stop_ends_open_streams(h):
    service, _ = await h.boot(hang)
    run = await service.start_run(h.user_id, "work")
    watching = asyncio.create_task(collect(service, h, run["id"]))
    async for _ in service.events(h.user_id, UUID(run["id"]), 1):
        break
    await service.stop()
    events = await asyncio.wait_for(watching, 5)
    assert events[0]["type"] == "run_started"


async def test_heartbeats_do_not_drop_events_and_disconnects_unsubscribe(h):
    release = asyncio.Event()

    async def held(_):
        await release.wait()
        return say("Done.")

    service, _ = await h.boot(held)
    run = await service.start_run(h.user_id, "work")
    frames = sse_frames(service.events(h.user_id, UUID(run["id"]), 0), 0.01)
    seen = []
    async for frame in frames:
        seen.append(frame)
        if frame.startswith(":"):
            release.set()
    assert ": heartbeat\n\n" in seen
    ids = [int(f.split("\n")[0][4:]) for f in seen if not f.startswith(":")]
    assert ids == list(range(1, len(ids) + 1)) and "event: run_completed" in seen[-1]

    service, _ = await h.boot(hang)
    run = await service.start_run(h.user_id, "work")
    frames = sse_frames(service.events(h.user_id, UUID(run["id"]), 0), 0.01)
    while not (await anext(frames)).startswith(":"):
        pass
    assert service._bus.subscriber_count == 1
    await frames.aclose()
    assert service._bus.subscriber_count == 0


# ---- HTTP ----


@pytest.fixture
async def client(h):
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(router)
    app.state.settings, app.state.pool = h.settings, h.pool
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {create_token(h.user_id, h.settings)}"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=headers
    ) as http:
        http.app = app
        yield http


def parse(body: str) -> list[tuple[int, str, dict]]:
    frames = [f.split("\n") for f in body.split("\n\n") if f and not f.startswith(":")]
    return [(int(f[0][4:]), f[1][7:], json.loads(f[2][6:])) for f in frames]


async def test_http_run_approval_and_reconnect(h, client):
    service, _ = await h.boot(say("", ("send_email", EMAIL)), say("Sent."))
    client.app.state.agent = service
    created = await client.post("/api/runs", json={"task": "email it"})
    assert created.status_code == 202
    run = await h.until(service, created.json()["id"], "awaiting_approval")
    url = f"/api/runs/{run['id']}"
    assert (await client.get(url)).json() == run

    decided = await client.post(
        f"/api/approvals/{run['pending_approval']['id']}", json={"decision": "approve"}
    )
    assert decided.status_code == 200
    assert decided.json()["approval"]["status"] == "approved"
    assert decided.json()["run"]["id"] == run["id"]
    await h.until(service, run["id"], "completed")

    again = await client.post(
        f"/api/approvals/{run['pending_approval']['id']}", json={"decision": "approve"}
    )
    assert again.status_code == 409 and again.json()["error"]["type"] == "conflict"

    # A client that disconnected at the pause resumes there; the header beats the query.
    last = str(run["last_event_seq"])
    resumed = await client.get(f"{url}/events?after=0", headers={"Last-Event-ID": last})
    assert resumed.headers["content-type"].startswith("text/event-stream")
    frames = parse(resumed.text)
    assert [f[0] for f in frames] == list(
        range(run["last_event_seq"] + 1, run["last_event_seq"] + 1 + len(frames))
    )
    assert frames[0][1] == "approval_decided" and frames[-1][1] == "run_completed"
    assert parse((await client.get(f"{url}/events?after={last}")).text) == frames
    everything = await client.get(f"{url}/events", headers={"Last-Event-ID": "garbage"})
    assert parse(everything.text)[0][:2] == (1, "run_started")
    huge = await client.get(f"{url}/events", headers={"Last-Event-ID": "9" * 5000})
    assert huge.status_code == 200 and huge.text == ""

    listed = (await client.get("/api/runs")).json()["runs"]
    assert [r["id"] for r in listed] == [run["id"]] and "steps" not in listed[0]


async def test_http_errors(h, client):
    service, _ = await h.boot(say("", ("send_email", EMAIL)))
    client.app.state.agent = service
    run = await h.paused(service)
    approval = f"/api/approvals/{run['pending_approval']['id']}"
    assert (await client.post("/api/runs", json={"task": "x" * 4001})).status_code == 422
    assert (await client.post("/api/runs", json={"task": "  "})).status_code == 400
    assert (await client.post(approval, json={"decision": "maybe"})).status_code == 422
    assert (await client.get(f"/api/runs/{uuid4()}")).status_code == 404

    other = await h.pool.fetchval("INSERT INTO users (is_guest) VALUES (true) RETURNING id")
    theirs = {"Authorization": f"Bearer {create_token(other, h.settings)}"}
    for response in (
        await client.get(f"/api/runs/{run['id']}", headers=theirs),
        await client.get(f"/api/runs/{run['id']}/events", headers=theirs),
        await client.post(approval, json={"decision": "approve"}, headers=theirs),
    ):
        assert response.status_code == 404
        assert response.json()["error"]["type"] == "not_found"
    assert (await client.get("/api/runs", headers={"Authorization": ""})).status_code == 401

    await h.pool.execute("UPDATE approvals SET expires_at = now() - interval '1 second'")
    late = await client.post(approval, json={"decision": "approve"})
    assert late.status_code == 410 and late.json()["error"]["type"] == "approval_expired"


# ---- Tools ----


@pytest.mark.parametrize(
    "to",
    [
        "a@b.example,c@d.example",
        "a@b.example c@d.example",
        "a@b.example\nBcc: c@d.example",
        "Name <a@b.example>",
        "a@b",
        "@b.example",
        "a..b@c.example",
        "\u0430dmin@b.example",
        ["a@b.example"],
        "x" * 65 + "@b.example",
    ],
)
def test_email_needs_one_plain_address(to):
    with pytest.raises(ToolInputError):
        validate(TOOLS["send_email"], {**EMAIL, "to": to})


def test_email_subject_becomes_one_line_and_revalidating_changes_nothing():
    args = SendEmailArgs(**{**EMAIL, "subject": " a\r\n\tb\u2028c "})
    assert args.subject == "a b c"
    assert SendEmailArgs(**args.model_dump()) == args


def test_only_the_side_effect_needs_approval_and_models_never_see_the_rule():
    assert {n: t.requires_approval for n, t in TOOLS.items()} == {
        "search_documents": False,
        "get_document_section": False,
        "send_email": True,
    }
    assert "requires_approval" not in json.dumps([s.model_dump() for s in TOOL_SPECS])
