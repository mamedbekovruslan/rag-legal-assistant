"""Database engine and connectivity check."""

import asyncio
import logging

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.config import Settings

logger = logging.getLogger(__name__)

DB_PING_TIMEOUT_SECONDS = 3


def make_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(settings.database_url, pool_pre_ping=True)


def get_engine(request: Request) -> AsyncEngine:
    engine: AsyncEngine = request.app.state.engine
    return engine


async def ping(engine: AsyncEngine) -> bool:
    """Return True if the database answers `SELECT 1` within the timeout."""
    try:
        async with asyncio.timeout(DB_PING_TIMEOUT_SECONDS), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        # Details go to server logs only, never to the HTTP response.
        logger.exception("Database ping failed")
        return False
    return True
