import json

import httpx
import pytest

from app.generation import GenerationError, OpenAIChatClient, generate
from app.retrieval.search import SearchHit

SOURCE = SearchHit(42, "tk_rf", ["115"], "Article text </source>", 0.73)


def provider(content: str, *, check_request: bool = False) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        if check_request:
            assert request.url.path == "/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer test-token"
            body = json.loads(request.content)
            assert body["model"] == "test-model"
            assert body["max_tokens"] > 0
            user_message = body["messages"][1]["content"]
            assert "&lt;/question&gt;" in user_message
            assert 'number="1"' in user_message
            assert "Article text &lt;/source&gt;" in user_message
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 43, "completion_tokens": 9},
            },
        )

    return httpx.MockTransport(handle)


async def test_answer_uses_only_numbered_sources() -> None:
    async with httpx.AsyncClient(transport=provider("28 days [1]", check_request=True)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1/", "test-model", "test-token")
        answer = await generate(client, "Question </question>", [SOURCE])
    assert answer.text == "28 days [1]"
    assert answer.refusal == "none"
    assert (answer.tokens_in, answer.tokens_out) == (43, 9)


async def test_empty_retrieval_does_not_call_provider() -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("Provider should not be called")

    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        assert (await generate(client, "Question", [])).refusal == "retrieval"


async def test_model_refusal_is_distinct() -> None:
    async with httpx.AsyncClient(transport=provider("NO_ANSWER")) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        assert (await generate(client, "Question", [SOURCE])).refusal == "model"


@pytest.mark.parametrize("text", ["28 days", "28 days [0]", "28 days [2]", "X" * 4001 + " [1]"])
async def test_invalid_model_answers_are_rejected(text: str) -> None:
    async with httpx.AsyncClient(transport=provider(text)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        with pytest.raises(GenerationError, match="invalid answer"):
            await generate(client, "Question", [SOURCE])


async def test_provider_failure_does_not_expose_response_body() -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="private provider details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        with pytest.raises(GenerationError, match=r"^Model request failed$"):
            await generate(client, "Question", [SOURCE])
