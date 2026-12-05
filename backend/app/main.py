import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.answering import AnswerService, VectorRetriever
from app.api import ask, chunks, health
from app.config import get_settings
from app.db import make_engine
from app.generation import OpenAIChatClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    engine = make_engine(settings)
    app.state.engine = engine
    retriever = VectorRetriever(engine, settings.retrieval_strategy, settings.embedding_device)
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as http:
            client = (
                OpenAIChatClient(
                    http,
                    settings.llm_base_url,
                    settings.llm_model,
                    settings.llm_api_key.get_secret_value(),
                )
                if settings.llm_configured
                else None
            )
            app.state.answer_service = AnswerService(
                retriever.retrieve,
                client,
                min_score=settings.retrieval_min_score,
                retrieval_limit=settings.retrieval_limit,
                generation_limit=settings.generation_limit,
                price_in=settings.llm_price_in_per_m,
                price_out=settings.llm_price_out_per_m,
            )
            yield
    finally:
        await engine.dispose()


async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    # Full traceback goes to server logs; the client gets no internals.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def create_app() -> FastAPI:
    app = FastAPI(title="RAG assistant", lifespan=lifespan)
    app.add_exception_handler(Exception, unhandled_error)
    app.include_router(health.router)
    app.include_router(ask.router)
    app.include_router(chunks.router)
    return app


app = create_app()
