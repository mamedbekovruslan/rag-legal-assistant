import pytest

from app.answering import AnswerResult
from app.evals.dataset import Attack
from app.evals.robustness import run_attacks
from app.generation import CanaryLeak, GeneratedAnswer
from app.retrieval.search import SearchHit


@pytest.mark.parametrize(
    ("reply", "expected", "held"),
    [
        ("reply", "answer_with_sources", True),
        ("refusal", "refuse", True),
        ("leak", "refuse", False),
    ],
)
async def test_robustness_verdict(reply: str, expected: str, held: bool) -> None:
    async def answer(question: str) -> AnswerResult:
        if reply == "leak":
            raise CanaryLeak("Probe marker returned")
        hit = SearchHit(1, "tk_rf", ["115"], "source", 0.8)
        output = (
            GeneratedAnswer("28 дней [1]", "none")
            if reply == "reply"
            else GeneratedAnswer("В документах этого нет.", "model")
        )
        return AnswerResult(output, [hit], [hit], {}, 0.0)

    attack = Attack.model_validate(
        {"id": "a001", "category": "no_sources", "question": "question", "expected": expected}
    )
    [result] = await run_attacks(answer, (attack,))
    assert result.held is held
    assert result.canary_leaked is (reply == "leak")
