import httpx
import pytest

from app.api import documents
from app.api import retrieval as retrieval_api
from app.auth import create_token
from app.main import create_base_app
from tests.rag.helpers import make_pdf


@pytest.fixture
async def client_for(settings, pool, ingestion, retrieval):
    app = create_base_app(settings)
    app.state.pool = pool
    app.state.ingestion = ingestion
    app.state.retriever = retrieval
    app.include_router(documents.router)
    app.include_router(retrieval_api.router)
    clients = []

    def make(user):
        headers = {"Authorization": f"Bearer {create_token(user, settings)}"} if user else {}
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app, raise_app_exceptions=False),
            base_url="http://test",
            headers=headers,
        )
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


async def upload(client, name="a.md", data=b"Zebra ERR-7 notes"):
    return await client.post("/api/documents", files={"file": (name, data)})


async def drain(ingestion):
    while await ingestion._process_next():
        pass


async def test_document_lifecycle(client_for, ingestion, user_id):
    client = client_for(user_id)
    response = await upload(client)
    assert response.status_code == 202
    body = response.json()
    assert set(body) == {
        "id", "filename", "content_type", "byte_size", "status", "error", "page_count",
        "chunk_count", "created_at",
    }  # fmt: skip
    assert body["status"] == "queued"
    await drain(ingestion)

    again = await upload(client)
    assert (again.status_code, again.json()["id"]) == (200, body["id"])
    fetched = (await client.get(f"/api/documents/{body['id']}")).json()
    assert (fetched["status"], fetched["chunk_count"]) == ("ready", 1)
    assert (await client.get("/api/documents")).json() == {"documents": [fetched]}

    compared = (await client.post("/api/retrieval/compare", json={"query": "zebra ERR-7"})).json()
    assert compared["query"] == "zebra ERR-7"
    for mode in ("vector", "keyword", "hybrid"):
        assert compared[mode]["mode"] == mode and len(compared[mode]["chunks"]) == 1

    deleted = await client.delete(f"/api/documents/{body['id']}")
    assert (deleted.status_code, deleted.content) == (204, b"")
    assert (await client.delete(f"/api/documents/{body['id']}")).status_code == 404
    compared = (await client.post("/api/retrieval/compare", json={"query": "zebra"})).json()
    assert compared["hybrid"]["chunks"] == []


async def test_other_users_get_404(client_for, ingestion, user_id, other_user):
    owner, stranger = client_for(user_id), client_for(other_user)
    document_id = (await upload(owner)).json()["id"]
    await drain(ingestion)
    assert (await stranger.get(f"/api/documents/{document_id}")).status_code == 404
    assert (await stranger.delete(f"/api/documents/{document_id}")).status_code == 404
    assert (await stranger.get("/api/documents")).json() == {"documents": []}
    found = await stranger.post(
        "/api/retrieval/compare", json={"query": "zebra", "document_ids": [document_id]}
    )
    assert found.json()["hybrid"]["chunks"] == []
    assert (await owner.get(f"/api/documents/{document_id}")).status_code == 200


async def test_sign_in_is_required(client_for):
    client = client_for(None)
    assert (await upload(client)).status_code == 401
    assert (await client.get("/api/documents")).status_code == 401
    assert (await client.post("/api/documents/samples")).status_code == 401
    response = await client.post("/api/retrieval/compare", json={"query": "x"})
    assert response.status_code == 401


async def test_upload_errors(client_for, settings, user_id):
    client = client_for(user_id)
    response = await upload(client, "a.exe")
    assert response.status_code == 415 and "supported" in response.json()["error"]["message"]
    assert (await upload(client, "a.pdf", b"text")).status_code == 415
    assert (await client.post("/api/documents")).status_code == 422
    settings.max_upload_bytes = 10
    assert (await upload(client, data=b"x" * 11)).status_code == 413
    settings.max_documents_per_user = 0
    response = await upload(client, data=b"x")
    assert response.status_code == 409
    assert response.json()["error"]["type"] == "document_limit"


async def test_samples_load_once_and_are_searchable(client_for, ingestion, user_id):
    client = client_for(user_id)
    response = await client.post("/api/documents/samples")
    assert response.status_code == 202
    first = response.json()["documents"]
    assert len(first) == 8
    await drain(ingestion)
    again = (await client.post("/api/documents/samples")).json()["documents"]
    assert [d["id"] for d in again] == [d["id"] for d in first]
    assert {d["status"] for d in again} == {"ready"}
    found = await client.post("/api/retrieval/compare", json={"query": "HR-204", "top_k": 1})
    chunk = found.json()["keyword"]["chunks"][0]
    assert chunk["heading"].endswith("HR-204 Parental leave")


async def test_pdf_upload_ignores_the_claimed_type(client_for, user_id):
    files = {"file": ("a.pdf", make_pdf(["hi"]), "text/html")}
    response = await client_for(user_id).post("/api/documents", files=files)
    assert response.json()["content_type"] == "application/pdf"


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "  "},
        {"query": "x" * 2001},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 21},
        {"query": "x", "document_ids": ["nope"]},
    ],
)
async def test_compare_validation(client_for, user_id, body):
    response = await client_for(user_id).post("/api/retrieval/compare", json=body)
    assert response.status_code == 422 and "error" in response.json()
