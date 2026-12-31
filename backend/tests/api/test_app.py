"""The fully wired application: real modules, PostgreSQL and mock providers."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from pydantic import SecretStr

from app import main
from app.main import create_app


@asynccontextmanager
async def running(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield app, client


@pytest.fixture
async def app_client(settings, pool):  # `pool` empties the tables
    async with running(settings) as (app, client):
        yield app, client


async def guest_headers(client) -> dict[str, str]:
    session = (await client.post("/api/auth/guest", json={})).json()
    return {"Authorization": f"Bearer {session['token']}"}


def frames(body: str) -> list[tuple[str, dict]]:
    found = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        if fields["data"] != "[DONE]":
            found.append((fields.get("event", "message"), json.loads(fields["data"])))
    return found


async def test_every_route_except_the_public_ones_needs_a_token(app_client):
    app, client = app_client
    public = {"/healthz", "/api/auth/guest", "/api/auth/register", "/api/auth/login"}
    checked = 0
    for path, operations in app.openapi()["paths"].items():
        if path in public:
            continue
        for method in operations:
            url = path
            for name in ("document_id", "run_id", "approval_id"):
                url = url.replace(f"{{{name}}}", "00000000-0000-0000-0000-000000000000")
            assert "{" not in url
            response = await client.request(method, url, json={})
            assert response.status_code == 401, (method, path)
            assert response.json()["error"]["type"] == "unauthorized"
            checked += 1
    assert checked >= 15


async def test_failover_is_visible_and_logged_under_the_response_id(app_client):
    app, client = app_client
    headers = await guest_headers(client)
    mode = await client.post(
        "/api/providers/mock/failure", json={"mode": "server_error"}, headers=headers
    )
    assert mode.json() == {"mode": "server_error"}
    response = await client.post(
        "/v1/chat/completions",
        json={"stream": True, "max_tokens": 3, "messages": [{"role": "user", "content": "Hi"}]},
        headers=headers | {"X-SafeRoute-Events": "true"},
    )
    types = [data["type"] for event, data in frames(response.text) if event == "status"]
    assert types == [
        "trying_provider",
        "switching_provider",
        "trying_provider",
        "streaming",
        "done",
    ]
    attempts = await app.state.pool.fetch(
        "SELECT provider, outcome FROM provider_attempts WHERE request_id = $1::text::uuid "
        "ORDER BY position",
        response.headers["x-request-id"],
    )
    assert [tuple(a) for a in attempts] == [
        ("mock-primary", "failed"),
        ("mock-backup", "succeeded"),
    ]


@pytest.mark.parametrize("char", ["\\u0000", "\\ud800"])
@pytest.mark.parametrize(
    ("path", "template"),
    [
        ("/api/runs", '{"task": "Find %s"}'),
        ("/api/retrieval/compare", '{"query": "Find %s"}'),
        (
            "/v1/chat/completions",
            '{"messages": [{"role": "user", "content": "Find %s"}], '
            '"saferoute": {"use_documents": true}}',
        ),
    ],
)
async def test_text_postgres_cannot_store_is_not_a_server_error(app_client, path, template, char):
    _, client = app_client
    headers = await guest_headers(client) | {"Content-Type": "application/json"}
    response = await client.post(path, content=template.replace("%s", char), headers=headers)
    assert response.status_code < 500


async def test_another_users_document_is_not_found(app_client):
    _, client = app_client
    owner, stranger = await guest_headers(client), await guest_headers(client)
    file = {"file": ("notes.md", b"# Returns\n\nItems can be returned within 30 days.")}
    document = await client.post("/api/documents", files=file, headers=owner)
    assert document.status_code == 202
    path = f"/api/documents/{document.json()['id']}"
    assert (await client.get(path, headers=owner)).status_code == 200
    assert (await client.get(path, headers=stranger)).status_code == 404
    assert (await client.delete(path, headers=stranger)).status_code == 404


async def test_general_limit_covers_feature_routes_once_per_request(settings, pool):
    limited = settings.model_copy(update={"ip_requests_per_minute": 6})
    async with running(limited) as (_, client):
        headers = await guest_headers(client)
        statuses = [(await client.get("/api/runs", headers=headers)).status_code for _ in range(6)]
        # The guest request used one of six. A double count would block sooner.
        assert statuses == [200] * 5 + [429]
        assert (await client.get("/healthz")).status_code == 200


@pytest.mark.parametrize("secret", [None, "", "too-short"])
async def test_production_refuses_a_weak_secret(settings, monkeypatch, secret):
    async def must_not_run(_):
        raise AssertionError("the database was touched before the check")

    monkeypatch.setattr(main, "migrate", must_not_run)
    changes = {"environment": "production"}
    if secret is not None:
        changes["auth_secret"] = SecretStr(secret)
    app = create_app(settings.model_copy(update=changes))
    with pytest.raises(RuntimeError, match="AUTH_SECRET"):
        async with app.router.lifespan_context(app):
            pass


async def test_production_starts_with_a_strong_secret(settings, pool):
    strong = {"environment": "production", "auth_secret": SecretStr("k" * 32)}
    async with running(settings.model_copy(update=strong)) as (_, client):
        assert (await client.get("/healthz")).status_code == 200


async def test_failed_startup_releases_what_was_opened(settings, pool, monkeypatch):
    from app.agent.service import AgentService

    async def broken(self):
        raise RuntimeError("cannot start")

    monkeypatch.setattr(AgentService, "start", broken)
    app = create_app(settings)
    before = asyncio.all_tasks()
    with pytest.raises(RuntimeError, match="cannot start"):
        async with app.router.lifespan_context(app):
            pass
    assert app.state.pool.is_closing()
    assert asyncio.all_tasks() == before  # the ingestion worker has stopped


async def test_shutdown_stops_background_work_and_closes_the_pool(settings, pool):
    before = asyncio.all_tasks()
    async with running(settings) as (app, _):
        assert asyncio.all_tasks() > before
    assert app.state.pool.is_closing()
    assert asyncio.all_tasks() == before
