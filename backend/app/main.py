import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import health
from app.config import get_settings
from app.db import make_engine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = make_engine(get_settings())
    app.state.engine = engine
    yield
    await engine.dispose()


async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    # Full traceback goes to server logs; the client gets no internals.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def create_app() -> FastAPI:
    app = FastAPI(title="RAG assistant", lifespan=lifespan)
    app.add_exception_handler(Exception, unhandled_error)
    app.include_router(health.router)
    return app


app = create_app()
