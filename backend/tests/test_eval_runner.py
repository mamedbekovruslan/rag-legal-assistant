"""The eval runner end to end, on a stub system with known answers."""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.evals.dataset import Dataset, LoadedDataset
from app.evals.judge import Judge
from app.evals.metrics import RetrievedChunk, summarize
from app.evals.runner import SystemAnswer, build_run_config, run_eval, write_run

DATASET = Dataset.model_validate(
    {
        "version": 1,
        "corpus": ["tk_rf"],
        "questions": [
            {
                "id": "q001",
                "type": "simple",
                "question": "Сколько дней отпуска?",
                "answer": "28 календарных дней.",
                "articles": ["tk_rf:115"],
            },
            {
                "id": "q002",
                "type": "multi",
                "question": "Можно ли уволить на больничном?",
                "answer": "Нельзя, кроме ликвидации.",
                "articles": ["tk_rf:81", "tk_rf:261"],
            },
            {
                "id": "q003",
                "type": "unanswerable",
                "question": "Какой МРОТ?",
                "answer": None,
                "articles": [],
            },
        ],
    }
)
LOADED = LoadedDataset(path=Path("evals/datasets/test.yaml"), sha256="0" * 64, dataset=DATASET)


def _chunks(*articles: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=i, document="tk_rf", article_numbers=(a,), score=1.0, char_count=1000
        )
        for i, a in enumerate(articles)
    ]


ANSWERS = {
    # 115 is 2nd; the answer cites a passed chunk; the judge says "correct".
    "Сколько дней отпуска?": SystemAnswer(
        text="28 календарных дней [2].",
        refusal="none",
        retrieved=_chunks("114", "115", "116", "120", "122"),
        passed_count=5,
        timings_ms={"retrieval": 100.0, "generation": 900.0},
        tokens_in=1000,
        tokens_out=50,
    ),
    # 81 is 1st, 261 not found; citation [9] points nowhere; the judge says "partial".
    "Можно ли уволить на больничном?": SystemAnswer(
        text="Нельзя [9].",
        refusal="none",
        retrieved=_chunks("81", "77", "80", "84.1", "179"),
        passed_count=5,
        timings_ms={"retrieval": 120.0, "generation": 1100.0},
        tokens_in=1200,
        tokens_out=40,
    ),
    # Nothing relevant found: refused before calling the LLM.
    "Какой МРОТ?": SystemAnswer(
        text="В документах этого нет.",
        refusal="retrieval",
        retrieved=[],
        passed_count=0,
        timings_ms={"retrieval": 90.0},
        tokens_in=0,
        tokens_out=0,
    ),
}


class StubSystem:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.answer_calls = 0

    async def retrieve(self, question: str, k: int) -> list[RetrievedChunk]:
        return ANSWERS[question].retrieved[:k]

    async def answer(self, question: str) -> SystemAnswer:
        self.answer_calls += 1
        if question == self.fail_on:
            raise RuntimeError("provider down, key=sk-should-not-leak")
        return ANSWERS[question]


class QueueClient:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int) -> str:
        return self.replies.pop(0)


def _judge() -> Judge:
    return Judge(
        QueueClient(
            '{"verdict": "correct", "reason": "ок"}',
            '{"verdict": "partial", "reason": "не всё"}',
        )
    )


async def test_full_run_summary() -> None:
    results = await run_eval(StubSystem(), DATASET, judge=_judge())
    summary = summarize(results, price_in_per_m=0.0, price_out_per_m=0.0)

    assert [r.verdict for r in results] == ["correct", "partial", None]  # no judge on refusals
    retrieval = summary.overall.retrieval
    assert retrieval is not None
    assert retrieval.answerable == 2
    assert retrieval.recall_at_5 == pytest.approx(0.75)  # (1 + 0.5) / 2
    assert retrieval.mrr_at_10 == pytest.approx(0.75)  # (1/2 + 1/1) / 2
    answers = summary.overall.answers
    assert answers is not None
    assert (answers.correct, answers.partial, answers.incorrect) == (1, 1, 0)
    assert answers.mean_score == pytest.approx(0.75)
    assert (answers.answered, answers.citations_valid, answers.without_citations) == (2, 1, 0)
    assert (answers.unanswerable, answers.refused_unanswerable) == (1, 1)
    assert answers.false_refusals == 0
    assert answers.refusals_by_kind == {"retrieval": 1}
    assert summary.by_type["multi"].retrieval is not None
    assert summary.by_type["multi"].retrieval.recall_at_5 == pytest.approx(0.5)
    assert summary.latency_ms["generation"].p50 == pytest.approx(1000.0)
    assert (summary.tokens_in, summary.tokens_out) == (2200, 90)
    assert summary.errors == 0


async def test_retrieval_only_without_llm() -> None:
    system = StubSystem()

    results = await run_eval(system, DATASET, judge=None, with_answers=False)
    summary = summarize(results, price_in_per_m=0.0, price_out_per_m=0.0)

    assert system.answer_calls == 0
    assert summary.overall.retrieval is not None
    assert summary.overall.retrieval.recall_at_5 == pytest.approx(0.75)
    assert summary.overall.answers is None
    assert all(result.retrieval_ms is not None for result in results)
    assert summary.latency_ms["retrieval"].p95 >= 0


async def test_failed_question_is_recorded_and_run_continues() -> None:
    results = await run_eval(
        StubSystem(fail_on="Сколько дней отпуска?"), DATASET, judge=_judge(), with_answers=True
    )

    assert results[0].error == "RuntimeError"  # the message may hold secrets, it is not kept
    assert results[1].answer is not None
    assert summarize(results, price_in_per_m=0.0, price_out_per_m=0.0).errors == 1


async def test_written_run_has_no_secrets(tmp_path: Path) -> None:
    settings = Settings(
        llm_base_url="https://llm.example.com/v1?token=url-secret-456",
        llm_api_key=SecretStr("sk-test-SECRET-123"),
        llm_model="test-model",
        judge_api_key=SecretStr("judge-SECRET-789"),
    )
    results = await run_eval(StubSystem(), DATASET, judge=_judge())
    summary = summarize(results, price_in_per_m=0.0, price_out_per_m=0.0)
    config = build_run_config(settings, name="test-run", dataset=LOADED, git_commit="abc1234")

    out = write_run(tmp_path, config, results, summary)

    files = sorted(p.name for p in out.iterdir())
    assert files == ["config.json", "results.jsonl", "summary.json", "summary.md"]
    assert (
        json.loads((out / "config.json").read_text(encoding="utf-8"))["llm_model"] == "test-model"
    )
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    everything = "".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    for secret in ("SECRET-123", "SECRET-789", "url-secret-456", "llm.example.com"):
        assert secret not in everything


async def test_existing_run_is_not_overwritten(tmp_path: Path) -> None:
    results = await run_eval(StubSystem(), DATASET, judge=None, with_answers=False)
    summary = summarize(results, price_in_per_m=0.0, price_out_per_m=0.0)
    config = build_run_config(Settings(), name="same", dataset=LOADED, git_commit="abc1234")
    write_run(tmp_path, config, results, summary)

    with pytest.raises(FileExistsError):
        write_run(tmp_path, config, results, summary)
