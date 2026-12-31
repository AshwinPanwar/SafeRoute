"""Error envelope, request IDs, CORS, body limits, logs and health checks."""

import json
import logging
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.gateway.types import GatewayError
from app.logs import JsonFormatter
from app.middleware import MAX_BODY_BYTES, MULTIPART_OVERHEAD_BYTES

ORIGIN = {"Origin": "http://localhost:3100"}


class Body(BaseModel):
    text: int


@pytest.fixture(autouse=True)
def routes(base_app):
    @base_app.get("/boom")
    async def boom():
        raise RuntimeError("secret internals")

    @base_app.get("/gateway")
    async def gateway():
        raise GatewayError(
            "all_providers_failed", "No provider left.", status=503, attempts=[{"provider": "a"}]
        )

    @base_app.get("/custom")
    async def custom():
        raise HTTPException(410, {"type": "approval_expired", "message": "Too late.", "id": 7})

    @base_app.get("/own-id")
    async def own_id():
        return StreamingResponse(iter(["x"]), headers={"X-Request-ID": "mine"})

    @base_app.get("/state-id")
    async def state_id(request: Request):
        return {"id": str(request.state.request_id)}

    @base_app.get("/half")
    async def half():
        async def chunks():
            yield b"part"
            raise RuntimeError("died")

        return StreamingResponse(chunks())

    @base_app.post("/v1/echo")
    @base_app.post("/echo")
    async def echo(body: Body):
        return body

    @base_app.post("/api/documents")
    async def upload(file: UploadFile):
        return {"size": len(await file.read())}


async def test_unexpected_errors_hide_details_and_keep_cors_headers(client):
    response = await client.get("/boom", headers=ORIGIN)
    assert response.status_code == 500
    assert response.json() == {
        "error": {"type": "internal_error", "message": "Something went wrong on our side."}
    }
    assert response.headers["access-control-allow-origin"] == ORIGIN["Origin"]
    UUID(response.headers["x-request-id"])


async def test_gateway_and_custom_errors_use_the_envelope(client):
    response = await client.get("/gateway")
    assert (response.status_code, response.json()) == (
        503,
        {
            "error": {
                "type": "all_providers_failed",
                "message": "No provider left.",
                "attempts": [{"provider": "a"}],
            }
        },
    )
    assert (await client.get("/custom")).json() == {
        "error": {"type": "approval_expired", "message": "Too late.", "id": 7}
    }


@pytest.mark.parametrize(
    ("method", "path", "status", "kind"),
    [("GET", "/missing", 404, "not_found"), ("DELETE", "/boom", 405, "method_not_allowed")],
)
async def test_routing_errors_use_the_envelope(client, method, path, status, kind):
    response = await client.request(method, path)
    assert response.status_code == status
    assert response.json()["error"]["type"] == kind
    assert "x-request-id" in response.headers


async def test_validation_errors_name_the_field_but_not_the_value(client):
    response = await client.post("/echo", json={"text": "my private prompt"})
    assert response.status_code == 422
    assert response.json()["error"]["fields"][0]["field"] == "text"
    assert "my private prompt" not in response.text
    openai_style = await client.post("/v1/echo", content=b"{bad json")
    assert openai_style.status_code == 400
    assert openai_style.json()["error"]["type"] == "invalid_request_error"


async def test_request_ids_are_unique_and_not_client_controlled(client):
    chosen = str(uuid4())
    first = await client.get("/state-id", headers={"X-Request-ID": chosen})
    second = await client.get("/state-id")
    assert first.headers["x-request-id"] == first.json()["id"] != chosen
    assert first.headers["x-request-id"] != second.headers["x-request-id"]


async def test_an_id_set_by_the_endpoint_is_kept_and_logged(client, caplog):
    caplog.set_level(logging.INFO, "saferoute.http")
    caplog.handler.setFormatter(JsonFormatter(include_exception_messages=False))
    response = await client.get("/own-id")
    assert response.headers.get_list("x-request-id") == ["mine"]
    assert json.loads(caplog.text.strip().splitlines()[-1])["request_id"] == "mine"


async def test_failure_after_the_response_starts_is_not_reported_as_success(client):
    response = await client.get("/half")
    # The connection is dropped after the partial body; no second response is appended.
    assert response.content == b"part"


async def test_cors_preflight(client):
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": (
            "authorization,content-type,last-event-id,x-saferoute-events"
        ),
    }
    allowed = await client.options("/echo", headers=ORIGIN | preflight)
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == ORIGIN["Origin"]
    refused = await client.options("/echo", headers={"Origin": "https://evil.test"} | preflight)
    assert "access-control-allow-origin" not in refused.headers
    exposed = (await client.get("/healthz", headers=ORIGIN)).headers[
        "access-control-expose-headers"
    ]
    assert "X-Request-ID" in exposed


async def test_declared_oversized_body_is_refused_before_it_is_read(client):
    read = False

    async def body():
        nonlocal read
        read = True
        yield b"{}"

    headers = {"Content-Length": str(MAX_BODY_BYTES + 1)} | ORIGIN
    response = await client.post("/echo", content=body(), headers=headers)
    assert response.status_code == 413
    assert response.json()["error"]["type"] == "payload_too_large"
    assert response.headers["access-control-allow-origin"] == ORIGIN["Origin"]
    assert not read


async def test_chunked_body_is_cut_off_at_the_limit(client):
    sent = 0

    async def body():
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b" " * (MAX_BODY_BYTES // 4)

    response = await client.post("/echo", content=body())
    assert response.status_code == 413
    assert sent == 5  # stopped at the first chunk over the limit


async def test_uploads_have_their_own_larger_limit(client, settings):
    size = settings.max_upload_bytes
    ok = await client.post("/api/documents", files={"file": ("a.md", b"x" * size)})
    assert ok.json() == {"size": size}

    async def chunked():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        yield b"x" * size
        yield b"x" * (MULTIPART_OVERHEAD_BYTES + 1)

    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    refused = await client.post("/api/documents", content=chunked(), headers=headers)
    assert refused.status_code == 413
    assert "10 MB" in refused.json()["error"]["message"]


async def test_access_log_has_metadata_only(client, caplog):
    caplog.set_level(logging.INFO, "saferoute.http")
    caplog.handler.setFormatter(JsonFormatter(include_exception_messages=False))
    response = await client.post(
        "/echo?q=private", json={"text": 41}, headers={"Authorization": "Bearer sometoken"}
    )
    line = caplog.text.strip().splitlines()[-1]
    entry = json.loads(line)
    assert entry["request_id"] == response.headers["x-request-id"]
    assert (entry["method"], entry["path"], entry["status"]) == ("POST", "/echo", 200)
    assert "sometoken" not in line and "private" not in line


def test_production_logs_omit_exception_messages():
    try:
        try:
            raise ValueError("user text")
        except ValueError as cause:
            raise RuntimeError("quoting user text") from cause
    except RuntimeError as exc:
        record = logging.LogRecord("x", 40, "f", 1, "failed", None, (type(exc), exc, None))
    production = JsonFormatter(include_exception_messages=False).format(record)
    assert "user text" not in production
    assert [e["type"] for e in json.loads(production)["exception"]] == [
        "RuntimeError",
        "ValueError",
    ]
    assert "user text" in JsonFormatter(include_exception_messages=True).format(record)


async def test_health_reflects_the_database(client, base_app, pool):
    assert (await client.get("/healthz")).json() == {"status": "ok"}

    class BrokenPool:
        async def fetchval(self, *_):
            raise ConnectionRefusedError("host=db.internal")

    base_app.state.pool = BrokenPool()
    response = await client.get("/healthz")
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "unavailable"
    assert "db.internal" not in response.text
