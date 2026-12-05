from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, MockTransport, Request, Response

from app.answering import AnswerResult, AnswerService, ProviderNotConfigured
from app.api.ask import get_answer_service
from app.generation import GeneratedAnswer, GenerationError, OpenAIChatClient
from app.main import create_app
from app.retrieval.search import SearchHit

HIT = SearchHit(42, "tk_rf", ["115"], "Текст статьи 115", 0.73)


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


class StubAnswerService:
    async def answer(self, question: str) -> AnswerResult:
        assert question == "Какой отпуск?"
        return AnswerResult(
            GeneratedAnswer("28 календарных дней [1]", "none", 50, 10),
            [HIT],
            [HIT],
            {"retrieval": 2.0, "generation": 10.0},
            0.0,
        )


async def test_ask_returns_citation_and_diagnostics(app: FastAPI, client: AsyncClient) -> None:
    app.dependency_overrides[get_answer_service] = StubAnswerService
    response = await client.post("/ask", json={"question": "  Какой отпуск?  "})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "28 календарных дней [1]"
    assert data["sources"] == [
        {"number": 1, "chunk_id": 42, "document_code": "tk_rf", "article_numbers": ["115"]}
    ]
    assert data["retrieved"][0]["score"] == 0.73
    assert data["tokens_in"] == 50


@pytest.mark.parametrize("question", ["  ", "x" * 2001])
async def test_ask_rejects_invalid_question(
    app: FastAPI, client: AsyncClient, question: str
) -> None:
    app.dependency_overrides[get_answer_service] = StubAnswerService
    response = await client.post("/ask", json={"question": question})
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("error", "status"), [(ProviderNotConfigured(), 503), (GenerationError("private"), 502)]
)
async def test_ask_hides_provider_errors(
    app: FastAPI, client: AsyncClient, error: Exception, status: int
) -> None:
    class FailingService:
        async def answer(self, question: str) -> AnswerResult:
            raise error

    app.dependency_overrides[get_answer_service] = FailingService
    response = await client.post("/ask", json={"question": "Какой отпуск?"})
    assert response.status_code == status
    assert "private" not in response.text


async def test_service_skips_generation_when_scores_are_too_low() -> None:
    async def retrieve(question: str, limit: int) -> list[SearchHit]:
        assert limit == 10
        return [HIT]

    def unexpected(_: Request) -> Response:
        pytest.fail("Provider should not be called")

    async with AsyncClient(transport=MockTransport(unexpected)) as http:
        service = AnswerService(retrieve, OpenAIChatClient(http, "http://test", "m"), min_score=0.8)
        reply = await service.answer("Какой отпуск?")
    assert reply.answer.refusal == "retrieval"
    assert reply.retrieved == [HIT]
    assert reply.sources == []
