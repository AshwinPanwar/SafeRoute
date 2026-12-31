import asyncpg

from app.db import connection_url, migrate, to_vector


async def test_migrations_are_idempotent(database_url):
    assert await migrate(database_url) == []


async def test_migrating_leaves_no_prepared_statements(database_url, monkeypatch):
    """A transaction-mode pooler hands the same session to the next process, which would then find
    statements with the names it is about to use."""
    connect, left = asyncpg.connect, []

    class Inspected(asyncpg.Connection):
        async def close(self, **kwargs):
            left.extend(await self.fetch("SELECT name FROM pg_prepared_statements"))
            await super().close(**kwargs)

    def spy(*args, **kwargs):
        return connect(*args, connection_class=Inspected, **kwargs)

    monkeypatch.setattr(asyncpg, "connect", spy)
    await migrate(database_url)
    assert [r["name"] for r in left if r["name"]] == []


async def test_vector_and_jsonb_round_trip(pool):
    vec = to_vector([1.0] + [0.0] * 383)
    assert await pool.fetchval("SELECT 1 - ($1::vector <=> $1::vector)", vec) == 1
    assert await pool.fetchval("SELECT $1::jsonb", {"a": [1]}) == {"a": [1]}


async def test_channel_binding_in_the_url_does_not_stop_the_connection(database_url):
    assert await migrate(f"{database_url}?channel_binding=require") == []


def test_other_connection_options_and_credentials_are_kept():
    url = "postgresql://user:p%40ss@host-pooler.example/db?sslmode=require&channel_binding=require"
    assert connection_url(url) == "postgresql://user:p%40ss@host-pooler.example/db?sslmode=require"
    assert connection_url("postgresql://u@127.0.0.1:1/db") == "postgresql://u@127.0.0.1:1/db"
