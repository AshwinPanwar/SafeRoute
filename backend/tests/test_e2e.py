"""One user's journey through the wired application, over HTTP and including a restart.

Everything is real except the model (mock providers) and the embeddings (the hash embedder).
"""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from app.gateway.providers.mock import MockAdapter
from app.main import create_app

TASK = "Find out what to do when a customer is charged twice, and email it to support@example.com"


@asynccontextmanager
async def running(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            yield client


@pytest.fixture(autouse=True)
def instant_mocks(monkeypatch):
    """Remove the mock model's typing delay. A simulated stall still waits to be cancelled."""
    defaults = MockAdapter.__init__.__kwdefaults__
    monkeypatch.setitem(defaults, "first_token_delay_s", 0)
    monkeypatch.setitem(defaults, "token_delay_s", 0)


async def guest(client) -> dict[str, str]:
    session = await client.post("/api/auth/guest", json={})
    return {"Authorization": f"Bearer {session.json()['token']}"}


async def poll(client, path, headers, ready):
    async with asyncio.timeout(15):
        while True:
            body = (await client.get(path, headers=headers)).json()
            if ready(body):
                return body
            await asyncio.sleep(0.02)


async def load_samples(client, headers) -> list[dict]:
    assert (await client.post("/api/documents/samples", headers=headers)).status_code == 202
    done = await poll(
        client,
        "/api/documents",
        headers,
        lambda b: all(d["status"] in ("ready", "failed") for d in b["documents"]),
    )
    return done["documents"]


async def ask(client, headers, question, mode="none") -> list[tuple[str, dict]]:
    """Stream one answer from the documents with the primary provider failing in `mode`."""
    changed = await client.post("/api/providers/mock/failure", json={"mode": mode}, headers=headers)
    assert changed.status_code == 200
    response = await client.post(
        "/v1/chat/completions",
        json={
            "stream": True,
            "messages": [{"role": "user", "content": question}],
            "saferoute": {"use_documents": True},
        },
        headers=headers | {"X-SafeRoute-Events": "true"},
    )
    assert response.status_code == 200
    events = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        data = fields["data"]
        events.append(
            (fields.get("event", "message"), data if data == "[DONE]" else json.loads(data))
        )
    return events


def visible_text(events) -> str:
    """What a client shows: tokens so far, cleared on every reset."""
    text = ""
    for name, data in events:
        if name == "status" and data["type"] == "stream_reset":
            text = ""
        elif name == "message" and data != "[DONE]" and data["choices"]:
            text += data["choices"][0]["delta"].get("content") or ""
    return text


@pytest.mark.parametrize(
    ("mode", "reason", "reset"),
    [
        ("server_error", "server_error", False),
        ("stall_first_token", "watchdog_timeout", False),
        ("stall_mid_stream", "watchdog_timeout", True),
        ("disconnect_mid_stream", "connection", True),
    ],
)
async def test_cited_answer_survives_a_failing_provider(settings, pool, mode, reason, reset):
    fast = settings.model_copy(update={"first_token_timeout_s": 0.2, "inter_token_timeout_s": 0.2})
    async with running(fast) as client:
        headers = await guest(client)
        documents = await load_samples(client, headers)
        assert documents and {d["status"] for d in documents} == {"ready"}
        events = await ask(client, headers, "What does ERR-4012 mean?", mode)

    names = [name for name, _ in events]
    statuses = [data for name, data in events if name == "status"]
    assert names[0] == "sources" and events[-1] == ("message", "[DONE]")
    assert any(s["type"] == "stream_reset" for s in statuses) is reset
    switch = next(s for s in statuses if s["type"] == "switching_provider")
    assert (switch["from"], switch["to"], switch["reason"]) == (
        "mock-primary",
        "mock-backup",
        reason,
    )
    assert statuses[-1]["type"] == "done"
    assert [a["outcome"] for a in statuses[-1]["attempts"]] == ["failed", "succeeded"]

    checked = next(data for name, data in events if name == "citations")
    supplied = [c["chunk_id"] for c in events[0][1]["chunks"]]
    assert "ERR-4012" in checked["text"] and checked["text"] == visible_text(events)
    assert checked["citations"] and checked["removed_labels"] == []
    for citation in checked["citations"]:
        assert citation["chunk_id"] == supplied[citation["label"] - 1]


async def test_run_paused_for_approval_survives_a_restart(settings, pool):
    async with running(settings) as client:
        headers = await guest(client)
        await load_samples(client, headers)
        run = (await client.post("/api/runs", json={"task": TASK}, headers=headers)).json()
        path = f"/api/runs/{run['id']}"
        paused = await poll(client, path, headers, lambda r: r["status"] != "running")
        assert paused["status"] == "awaiting_approval"
    assert await pool.fetchval("SELECT count(*) FROM simulated_emails") == 0

    async with running(settings) as client:  # a new process, as far as the run can tell
        assert (await client.get(path, headers=headers)).json() == paused
        approval = f"/api/approvals/{paused['pending_approval']['id']}"
        approve = {"decision": "approve"}
        stranger = await guest(client)
        assert (await client.post(approval, json=approve, headers=stranger)).status_code == 404
        answers = await asyncio.gather(
            *(client.post(approval, json=approve, headers=headers) for _ in range(3))
        )
        assert sorted(a.status_code for a in answers) == [200, 409, 409]
        done = await poll(client, path, headers, lambda r: r["status"] != "running")

        emails = await pool.fetch("SELECT recipient, subject, body FROM simulated_emails")
        shown = paused["pending_approval"]["arguments"]
        assert [tuple(e) for e in emails] == [(shown["to"], shown["subject"], shown["body"])]
        assert done["status"] == "completed" and done["citations"]

        replay = await client.get(
            f"{path}/events", headers=headers | {"Last-Event-ID": str(paused["last_event_seq"])}
        )
        ids = [int(line[4:]) for line in replay.text.splitlines() if line.startswith("id: ")]
        assert ids == list(range(paused["last_event_seq"] + 1, done["last_event_seq"] + 1))
        assert replay.text.rstrip().rsplit("event: ", 1)[1].startswith("run_completed")


async def test_metrics_and_account_upgrade_cover_the_whole_session(settings, pool):
    async with running(settings) as client:
        headers = await guest(client)
        documents = await load_samples(client, headers)
        await ask(client, headers, "How do I return an item?")
        await ask(client, headers, "How do I return an item?", "server_error")
        metrics = (await client.get("/api/metrics", headers=headers)).json()
        assert metrics["totals"]["requests"] == metrics["totals"]["succeeded"] == 2
        assert metrics["totals"]["fallback_requests"] == 1
        assert metrics["fallback_reasons"] == [{"reason": "server_error", "count": 1}]

        account = {"email": "person@example.com", "password": "a-long-password"}
        registered = await client.post("/api/auth/register", json=account, headers=headers)
        assert registered.status_code < 300
        login = (await client.post("/api/auth/login", json=account)).json()
        headers = {"Authorization": f"Bearer {login['token']}"}
        kept = (await client.get("/api/documents", headers=headers)).json()["documents"]
        assert {d["id"] for d in kept} == {d["id"] for d in documents}
        after = (await client.get("/api/metrics", headers=headers)).json()
        assert after["totals"]["requests"] == 2
