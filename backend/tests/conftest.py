"""Shared fixtures. Database tests run against real PostgreSQL with pgvector.

Each session creates and drops its own database, so parallel test runs do not collide.
"""

import os
from uuid import UUID, uuid4

import asyncpg
import pytest

from app.config import Settings
from app.db import create_pool, migrate

ADMIN_URL = os.environ.get(
    "TEST_DATABASE_ADMIN_URL", "postgresql://saferoute@127.0.0.1:55432/postgres"
)


@pytest.fixture(scope="session")
def database_url():
    import asyncio

    name = f"test_{uuid4().hex[:12]}"
    url = ADMIN_URL.rsplit("/", 1)[0] + f"/{name}"

    async def admin(sql: str) -> None:
        conn = await asyncpg.connect(ADMIN_URL)
        try:
            await conn.execute(sql)
        finally:
            await conn.close()

    asyncio.run(admin(f'CREATE DATABASE "{name}"'))
    try:
        asyncio.run(migrate(url))
        yield url
    finally:
        asyncio.run(admin(f'DROP DATABASE "{name}" WITH (FORCE)'))


@pytest.fixture
def settings(database_url) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        embedding_backend="hash",
        ip_requests_per_minute=100_000,
        ip_llm_requests_per_minute=100_000,
    )


@pytest.fixture
async def pool(settings):
    """A pool on an empty schema: every table is truncated before the test."""
    pool = await create_pool(settings)
    tables = await pool.fetch(
        "SELECT tablename FROM pg_tables "
        "WHERE schemaname = 'public' AND tablename <> 'schema_migrations'"
    )
    await pool.execute("TRUNCATE " + ", ".join(f'"{t["tablename"]}"' for t in tables) + " CASCADE")
    yield pool
    await pool.close()


@pytest.fixture
async def user_id(pool) -> UUID:
    return await pool.fetchval("INSERT INTO users (is_guest) VALUES (true) RETURNING id")
