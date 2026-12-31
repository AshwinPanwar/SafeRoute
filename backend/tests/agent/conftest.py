import pytest

from tests.agent.harness import Harness


@pytest.fixture
async def h(pool, settings, user_id):
    harness = Harness(pool, settings, user_id)
    yield harness
    for service in harness.services:
        await service.stop()
