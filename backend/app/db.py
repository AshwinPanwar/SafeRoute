"""Connection pool and a minimal forward-only migration runner."""

import asyncio
import json
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import asyncpg

from app.config import Settings, get_settings

MIGRATIONS = Path(__file__).parent / "migrations"
_MIGRATION_LOCK = 7_264_001


async def _init_connection(conn: asyncpg.Connection) -> None:
    """jsonb columns read and write plain Python objects."""
    await conn.set_type_codec("jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


def connection_url(database_url: str) -> str:
    """Drop `channel_binding`, which hosts such as Neon put in the connection strings they give out.

    asyncpg does not implement it and would send it to the server as an unknown setting, which
    refuses the connection. TLS is still controlled by `sslmode`.
    """
    parts = urlsplit(database_url)
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "channel_binding"
    ]
    return urlunsplit(parts._replace(query=urlencode(query)))


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        connection_url(settings.database_url),
        min_size=1,
        max_size=10,
        command_timeout=30,
        statement_cache_size=settings.database_statement_cache_size,
        init=_init_connection,
    )


async def migrate(database_url: str) -> list[str]:
    """Apply pending migrations in filename order and return the ones applied."""
    # No prepared statements: behind a transaction-mode pooler the server session may still hold
    # those of the previous process, under the same names. They would save nothing here anyway.
    conn = await asyncpg.connect(connection_url(database_url), statement_cache_size=0)
    applied: list[str] = []
    try:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK)
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            done = {r["name"] for r in await conn.fetch("SELECT name FROM schema_migrations")}
            for path in sorted(MIGRATIONS.glob("*.sql")):
                if path.name in done:
                    continue
                await conn.execute(path.read_text())
                await conn.execute("INSERT INTO schema_migrations (name) VALUES ($1)", path.name)
                applied.append(path.name)
    finally:
        await conn.close()
    return applied


def to_vector(values: list[float]) -> str:
    """Encode an embedding for a `$1::vector` parameter."""
    return "[" + ",".join(f"{v:.8g}" for v in values) + "]"


if __name__ == "__main__":
    print("Applied:", asyncio.run(migrate(get_settings().database_url)) or "nothing to do")
