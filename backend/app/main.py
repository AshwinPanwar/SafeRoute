"""Application factory: wires the modules together and owns their lifecycle."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import asyncpg
import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.db import create_pool, migrate
from app.errors import install_error_handlers
from app.limits import Limits, ip_limit
from app.logs import configure_logging
from app.middleware import REQUEST_ID_HEADER, BodyLimit, CatchErrors, RequestContext

logger = logging.getLogger("saferoute")

MIN_PRODUCTION_SECRET_LENGTH = 32
HEALTH_CHECK_TIMEOUT_S = 3.0


def check_production_settings(settings: Settings) -> None:
    if settings.environment != "production":
        return
    secret = settings.auth_secret.get_secret_value()
    default = Settings.model_fields["auth_secret"].default.get_secret_value()
    if secret == default or len(secret) < MIN_PRODUCTION_SECRET_LENGTH:
        raise RuntimeError(
            f"AUTH_SECRET must be a random value of at least {MIN_PRODUCTION_SECRET_LENGTH} "
            "characters in production. Generate one with: openssl rand -hex 32"
        )


def create_client() -> httpx.AsyncClient:
    """The client all providers share.

    It has no connection limit. Every stream holds a connection, so a limit would make requests
    wait on each other and then report a healthy provider as unreachable. There is no read timeout
    because the gateway's watchdog decides when a silent stream is dead.
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(30, connect=5, read=None),
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
    )


async def _close_pool(pool: asyncpg.Pool) -> None:
    try:
        await asyncio.wait_for(pool.close(), timeout=5)
    except TimeoutError:
        pool.terminate()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start services in dependency order.

    Each registers its cleanup as soon as it exists, so shutdown runs in reverse and a failure
    part-way through startup still releases everything already opened.
    """
    from app.agent.service import AgentService
    from app.gateway.providers.mock import FailureStore
    from app.gateway.providers.registry import build_adapters
    from app.gateway.service import GatewayService
    from app.rag.embeddings import build_embedder
    from app.rag.ingestion import IngestionService
    from app.rag.service import RetrievalService

    state = app.state
    settings: Settings = state.settings
    check_production_settings(settings)

    async with AsyncExitStack() as cleanup:
        applied = await migrate(settings.database_url)
        logger.info("database ready", extra={"migrations_applied": applied})

        state.pool = await create_pool(settings)
        cleanup.push_async_callback(_close_pool, state.pool)

        client = create_client()
        cleanup.push_async_callback(client.aclose)

        state.failures = FailureStore()
        adapters = build_adapters(settings, client, failures=state.failures)
        state.gateway = GatewayService(settings, adapters, state.pool)
        cleanup.push_async_callback(state.gateway.aclose)

        embedder = build_embedder(settings)
        if hasattr(embedder, "aclose"):
            cleanup.push_async_callback(embedder.aclose)
        state.retriever = RetrievalService(state.pool, embedder, settings)

        state.ingestion = IngestionService(state.pool, embedder, settings)
        cleanup.push_async_callback(state.ingestion.stop)
        await state.ingestion.start()

        state.agent = AgentService(state.pool, state.gateway, state.retriever, settings)
        cleanup.push_async_callback(state.agent.stop)
        await state.agent.start()

        logger.info("started", extra={"providers": [a.name for a in adapters]})
        yield


async def healthz(request: Request) -> dict[str, str]:
    try:
        async with asyncio.timeout(HEALTH_CHECK_TIMEOUT_S):
            await request.app.state.pool.fetchval("SELECT 1")
    except (TimeoutError, OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
        logger.warning("health check failed", exc_info=True)
        raise HTTPException(503, "The database is unavailable.") from None
    return {"status": "ok"}


def create_base_app(settings: Settings) -> FastAPI:
    """Everything except the feature routers: middleware, error handling and the health check."""
    app = FastAPI(
        title="SafeRoute",
        lifespan=lifespan,
        # Outermost first. CORS wraps CatchErrors and BodyLimit so browsers can read their errors.
        middleware=[
            Middleware(RequestContext),
            Middleware(
                CORSMiddleware,
                allow_origins=[
                    o.strip().rstrip("/") for o in settings.cors_origins.split(",") if o.strip()
                ],
                allow_methods=["GET", "POST", "DELETE"],
                allow_headers=[
                    "Authorization",
                    "Content-Type",
                    "Last-Event-ID",
                    "X-SafeRoute-Events",
                ],
                expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
                max_age=600,
            ),
            Middleware(CatchErrors),
            Middleware(BodyLimit, max_upload_bytes=settings.max_upload_bytes),
        ],
    )
    app.state.settings = settings
    app.state.limits = Limits(settings)
    install_error_handlers(app)
    app.add_api_route("/healthz", healthz, methods=["GET"], tags=["health"])
    return app


def create_app(settings: Settings | None = None) -> FastAPI:
    from app.api import auth, chat, documents, metrics, providers, retrieval, runs

    settings = settings or get_settings()
    configure_logging(production=settings.environment == "production")
    app = create_base_app(settings)
    for module in (auth, chat, providers, metrics, documents, retrieval, runs):
        # Routers may also declare ip_limit. FastAPI resolves it once per request.
        app.include_router(module.router, dependencies=[Depends(ip_limit)])
    return app


def __getattr__(name: str) -> FastAPI:
    """Build the module-level `app` on first use, so importing this module has no side effects."""
    if name == "app":
        globals()["app"] = instance = create_app()
        return instance
    raise AttributeError(name)
