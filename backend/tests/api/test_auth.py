import asyncio
from uuid import uuid4

import pytest

from app import auth as auth_module
from app.auth import check_password, create_token, hash_password, normalise_email, verify_token

PASSWORD = "correct horse battery"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def register(client, email="ana@example.com", password=PASSWORD, headers=None):
    return await client.post(
        "/api/auth/register", json={"email": email, "password": password}, headers=headers
    )


# ---- Tokens ----


def test_token_round_trip_and_expiry(settings):
    user = uuid4()
    token = create_token(user, settings, now=1000)
    ttl = settings.auth_token_ttl_seconds
    assert verify_token(token, settings, now=1000 + ttl - 1) == user
    assert verify_token(token, settings, now=1000 + ttl) is None


def test_token_signed_with_another_secret_is_rejected(settings):
    other = settings.model_copy(update={"auth_secret": type(settings.auth_secret)("x" * 40)})
    assert verify_token(create_token(uuid4(), other), settings) is None


def test_swapping_the_payload_invalidates_the_signature(settings):
    mine, theirs = (create_token(uuid4(), settings).split(".") for _ in range(2))
    assert verify_token(".".join([mine[0], theirs[1], mine[2]]), settings) is None


@pytest.mark.parametrize("token", ["", ".", "..", "v1.e30.", "a.b.c.d", "v1.é.ü", "x" * 5000])
def test_malformed_tokens_are_rejected(settings, token):
    assert verify_token(token, settings) is None


@pytest.mark.parametrize("payload", ["[]", "{}", "nope", '{"sub":"x","exp":9e9}'])
def test_correctly_signed_but_invalid_payload_is_rejected(settings, payload):
    signed = "v1." + auth_module._encode(payload.encode())
    assert verify_token(f"{signed}.{auth_module._sign(signed, settings)}", settings) is None


# ---- Passwords ----


async def test_hashes_are_salted_and_verified():
    first, second = await asyncio.gather(hash_password(PASSWORD), hash_password(PASSWORD))
    assert first != second
    assert PASSWORD not in first
    assert await check_password(PASSWORD, first)
    assert not await check_password(PASSWORD + "x", first)


async def test_event_loop_runs_while_hashing():
    task = asyncio.create_task(hash_password(PASSWORD))
    ticks = 0
    while not task.done():
        await asyncio.sleep(0.001)
        ticks += 1
    assert ticks > 5


def test_email_normalisation():
    assert normalise_email("  Ana@Example.COM ") == "ana@example.com"
    for bad in ("", "ana", "ana@", "@example.com", "ana@example", "a b@example.com"):
        with pytest.raises(ValueError):
            normalise_email(bad)


# ---- Endpoints ----


async def test_guest_can_call_me(client):
    session = (await client.post("/api/auth/guest", json={})).json()
    assert session["user"]["is_guest"] is True and session["user"]["email"] is None
    me = await client.get("/api/auth/me", headers=bearer(session["token"]))
    assert me.json() == session["user"]


@pytest.mark.parametrize("header", [{}, {"Authorization": "Basic abc"}, bearer("garbage")])
async def test_me_requires_a_valid_token(client, header):
    response = await client.get("/api/auth/me", headers=header)
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "unauthorized"
    assert response.headers["www-authenticate"] == "Bearer"


async def test_token_of_a_deleted_user_is_rejected(client, pool):
    session = (await client.post("/api/auth/guest", json={})).json()
    await pool.execute("DELETE FROM users")
    response = await client.get("/api/auth/me", headers=bearer(session["token"]))
    assert response.status_code == 401


async def test_register_then_login_ignores_email_case(client, pool):
    created = await register(client, "Ana@Example.com")
    assert created.status_code == 200
    login = await client.post(
        "/api/auth/login", json={"email": "ANA@example.com ", "password": PASSWORD}
    )
    assert login.json()["user"] == created.json()["user"]
    assert login.json()["user"] == {
        "id": created.json()["user"]["id"],
        "email": "ana@example.com",
        "is_guest": False,
    }


async def test_login_failures_are_indistinguishable(client, monkeypatch):
    await register(client)
    hashes = 0
    original = auth_module._matches

    def counting(*args):
        nonlocal hashes
        hashes += 1
        return original(*args)

    monkeypatch.setattr(auth_module, "_matches", counting)
    bodies = []
    for email in ("ana@example.com", "nobody@example.com", "not-an-email"):
        response = await client.post(
            "/api/auth/login", json={"email": email, "password": "wrong password"}
        )
        assert response.status_code == 401
        bodies.append(response.json())
    assert bodies[0] == bodies[1] == bodies[2]
    assert hashes == 3  # the slow step runs even when there is no such user


async def test_short_password_is_refused_without_echoing_it(client):
    response = await register(client, password="hunter2")
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "validation_error"
    assert "password" in response.json()["error"]["message"]
    assert "hunter2" not in response.text


async def test_duplicate_email_conflicts(client):
    await register(client)
    response = await register(client, "ANA@example.com")
    assert response.status_code == 409


async def test_guest_upgrade_keeps_the_same_user_and_documents(client, pool):
    guest = (await client.post("/api/auth/guest", json={})).json()
    await pool.execute(
        "INSERT INTO documents (user_id, filename, content_type, byte_size, content_hash) "
        "VALUES ($1::text::uuid, 'a.md', 'text/markdown', 1, 'h')",
        guest["user"]["id"],
    )
    upgraded = (await register(client, headers=bearer(guest["token"]))).json()
    assert upgraded["user"]["id"] == guest["user"]["id"]
    assert upgraded["user"]["is_guest"] is False
    owner = await pool.fetchval("SELECT user_id FROM documents")
    assert str(owner) == upgraded["user"]["id"]


async def test_registering_with_a_dead_guest_token_creates_nothing(client, pool):
    guest = (await client.post("/api/auth/guest", json={})).json()
    await pool.execute("DELETE FROM users")
    response = await register(client, headers=bearer(guest["token"]))
    assert response.status_code == 401
    assert await pool.fetchval("SELECT count(*) FROM users") == 0


async def test_concurrent_guest_upgrades_succeed_once(client, pool):
    guest = (await client.post("/api/auth/guest", json={})).json()
    responses = await asyncio.gather(
        *(register(client, f"u{i}@example.com", headers=bearer(guest["token"])) for i in range(4))
    )
    assert sorted(r.status_code for r in responses) == [200, 409, 409, 409]
    assert await pool.fetchval("SELECT count(*) FROM users") == 1
    winner = next(r.json()["user"]["email"] for r in responses if r.status_code == 200)
    assert await pool.fetchval("SELECT email FROM users") == winner


async def test_concurrent_registrations_of_one_email_succeed_once(client, pool):
    responses = await asyncio.gather(*(register(client) for _ in range(3)))
    assert sorted(r.status_code for r in responses) == [200, 409, 409]
    assert await pool.fetchval("SELECT count(*) FROM users") == 1


async def test_failed_upgrade_leaves_the_guest_untouched(client, pool):
    await register(client)
    guest = (await client.post("/api/auth/guest", json={})).json()
    assert (await register(client, headers=bearer(guest["token"]))).status_code == 409
    me = await client.get("/api/auth/me", headers=bearer(guest["token"]))
    assert me.json()["is_guest"] is True


async def test_registering_while_signed_in_creates_a_second_account(client):
    first = (await register(client)).json()
    second = (await register(client, "bo@example.com", headers=bearer(first["token"]))).json()
    assert second["user"]["id"] != first["user"]["id"]


@pytest.mark.parametrize("path", ["register", "login"])
@pytest.mark.parametrize(
    "body",
    [
        rb'{"email": "a\ud800@example.com", "password": "long enough"}',
        rb'{"email": "a@example.com", "password": "long enough \ud800"}',
        rb'{"email": "a\u0000@example.com", "password": "long enough"}',
        rb'{"email": "a@example.com", "password": "long enough \u0000"}',
    ],
)
async def test_unstorable_text_never_causes_a_server_error(client, path, body):
    response = await client.post(
        f"/api/auth/{path}", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code in (200, 401, 422)
