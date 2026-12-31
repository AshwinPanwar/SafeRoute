"""A small app with the real middleware, error handling and auth, but no feature modules."""

import httpx
import pytest

from app.api import auth
from app.main import create_base_app


@pytest.fixture
def base_app(settings, pool):
    app = create_base_app(settings)
    app.state.pool = pool
    app.include_router(auth.router)
    return app


@pytest.fixture
async def client(base_app):
    transport = httpx.ASGITransport(base_app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
