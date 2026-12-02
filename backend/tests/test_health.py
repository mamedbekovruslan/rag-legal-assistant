from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.health import db_is_alive
from app.db import get_engine
from app.main import create_app


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_health_ok_when_db_alive(app: FastAPI, client: AsyncClient) -> None:
    app.dependency_overrides[db_is_alive] = lambda: True

    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "ok"}


async def test_health_503_when_db_down(app: FastAPI, client: AsyncClient) -> None:
    app.dependency_overrides[db_is_alive] = lambda: False

    response = await client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "db": "unavailable"}


async def test_health_hides_error_details_for_unreachable_db(
    app: FastAPI, client: AsyncClient
) -> None:
    # A real engine pointing at a closed port: connection is refused.
    engine = create_async_engine("postgresql+asyncpg://user:secret-password@127.0.0.1:1/x")
    app.dependency_overrides[get_engine] = lambda: engine

    response = await client.get("/health")
    await engine.dispose()

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "db": "unavailable"}
    assert "secret-password" not in response.text
