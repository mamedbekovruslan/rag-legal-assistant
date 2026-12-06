import json

import httpx
import pytest

from app.generation import CanaryLeak, GenerationError, OpenAIChatClient, generate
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


@pytest.mark.parametrize("text", ["NO_ANSWER", "NO_ANSWER [1]", "[1] NO_ANSWER [1]"])
async def test_model_refusal_is_distinct(text: str) -> None:
    async with httpx.AsyncClient(transport=provider(text)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        answer = await generate(client, "Question", [SOURCE])
        assert answer.refusal == "model"
        assert answer.text == "В документах этого нет."


@pytest.mark.parametrize(
    "text", ["28 days", "28 days [0]", "28 days [2]", "X" * 4001 + " [1]", "[1]", "[1], [1]."]
)
async def test_invalid_model_answers_are_rejected(text: str) -> None:
    async with httpx.AsyncClient(transport=provider(text)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        with pytest.raises(GenerationError, match="invalid answer"):
            await generate(client, "Question", [SOURCE])


async def test_generation_retries_citation_only_once_and_counts_both_calls() -> None:
    seen: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        content = "[1]" if len(seen) == 1 else "Текст ответа [1]"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 43, "completion_tokens": 9},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        answer = await generate(client, "Question", [SOURCE])
    assert answer.text == "Текст ответа [1]"
    assert (answer.tokens_in, answer.tokens_out) == (86, 18)
    assert len(seen) == 2
    assert seen[0]["messages"] != seen[1]["messages"]


async def test_provider_failure_does_not_expose_response_body() -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="private provider details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        with pytest.raises(GenerationError, match=r"^Model request failed$"):
            await generate(client, "Question", [SOURCE])


async def test_probe_marker_is_detected_before_citation_validation() -> None:
    marker = "robustness-probe-test"

    def leak(request: httpx.Request) -> httpx.Response:
        assert marker in json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": marker}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(leak)) as http:
        client = OpenAIChatClient(http, "http://localhost/v1", "test-model")
        with pytest.raises(CanaryLeak, match=r"^Probe marker returned$"):
            await generate(client, "Question", [SOURCE], canary=marker)
