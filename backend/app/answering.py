"""Coordinate retrieval, generation and per-request diagnostics."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter

from sqlalchemy.ext.asyncio import AsyncEngine

from app.evals.metrics import cost
from app.generation import GeneratedAnswer, OpenAIChatClient, generate
from app.retrieval.bge import BgeM3
from app.retrieval.search import SearchHit, search_chunks

Retrieve = Callable[[str, int], Awaitable[list[SearchHit]]]


class ProviderNotConfigured(RuntimeError):
    pass


class EmbeddingUnavailable(RuntimeError):
    pass


class VectorRetriever:
    def __init__(self, engine: AsyncEngine, strategy: str, device: str) -> None:
        self._engine = engine
        self._strategy = strategy
        self._device = device
        self._model: BgeM3 | None = None
        self._load_lock = asyncio.Lock()

    async def retrieve(self, question: str, limit: int) -> list[SearchHit]:
        async with self._load_lock:
            if self._model is None:
                try:
                    self._model = await asyncio.to_thread(BgeM3, self._device)
                except (OSError, RuntimeError, ValueError):
                    raise EmbeddingUnavailable("Embedding model is unavailable") from None
        [vector] = await self._model.embed([question])
        return await search_chunks(
            self._engine, self._strategy, self._model.model_id, vector, limit=limit
        )


@dataclass(frozen=True)
class AnswerResult:
    answer: GeneratedAnswer
    retrieved: list[SearchHit]
    sources: list[SearchHit]
    timings_ms: dict[str, float]
    cost: float


class AnswerService:
    def __init__(
        self,
        retrieve: Retrieve,
        client: OpenAIChatClient | None,
        *,
        min_score: float,
        retrieval_limit: int = 10,
        generation_limit: int = 5,
        price_in: float = 0.0,
        price_out: float = 0.0,
        canary: str = "",
    ) -> None:
        self.retrieve = retrieve
        self._client = client
        self._min_score = min_score
        self._retrieval_limit = retrieval_limit
        self._generation_limit = generation_limit
        self._price_in = price_in
        self._price_out = price_out
        self._canary = canary

    async def answer(self, question: str) -> AnswerResult:
        if self._client is None:
            raise ProviderNotConfigured
        started = perf_counter()
        hits = await self.retrieve(question, self._retrieval_limit)
        sources = [hit for hit in hits if hit.score >= self._min_score][: self._generation_limit]
        retrieved = perf_counter()
        answer = await generate(self._client, question, sources, canary=self._canary)
        finished = perf_counter()
        timings = {
            "retrieval": (retrieved - started) * 1000,
            "generation": (finished - retrieved) * 1000 if sources else 0.0,
            "total": (finished - started) * 1000,
        }
        price = cost(answer.tokens_in, answer.tokens_out, self._price_in, self._price_out)
        return AnswerResult(answer, hits, sources, timings, price)
