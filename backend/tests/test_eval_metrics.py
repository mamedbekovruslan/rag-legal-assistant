"""Metric formulas on small hand-computed examples."""

from typing import Literal

import pytest

from app.evals.metrics import (
    AnswerRecord,
    Refusal,
    RetrievedChunk,
    attack_held,
    citation_numbers,
    citations_valid,
    cost,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def _chunks(*articles: str | tuple[str, ...]) -> list[RetrievedChunk]:
    """One chunk per argument; a tuple means a chunk that spans several articles."""
    return [
        RetrievedChunk(
            chunk_id=i,
            document="tk_rf",
            article_numbers=(a,) if isinstance(a, str) else a,
            score=1.0 - i / 100,
            char_count=1000,
        )
        for i, a in enumerate(articles)
    ]


RETRIEVED = _chunks("114", "115", "116", "120", "122", "60", "61", "62", "63", "64", "81")


def test_recall_found_on_second_place() -> None:
    assert recall_at_k(["tk_rf:115"], RETRIEVED, 5) == 1.0


def test_recall_not_found() -> None:
    assert recall_at_k(["tk_rf:200"], RETRIEVED, 5) == 0.0


def test_recall_only_counts_first_k() -> None:
    # Article 81 is 11th: outside both top-5 and top-10.
    assert recall_at_k(["tk_rf:81"], RETRIEVED, 10) == 0.0
    assert recall_at_k(["tk_rf:64"], RETRIEVED, 5) == 0.0
    assert recall_at_k(["tk_rf:64"], RETRIEVED, 10) == 1.0


def test_recall_two_gold_articles_one_found() -> None:
    assert recall_at_k(["tk_rf:115", "tk_rf:200"], RETRIEVED, 5) == 0.5


def test_recall_chunk_spanning_two_articles_counts_for_both() -> None:
    retrieved = _chunks(("126", "127"))

    assert recall_at_k(["tk_rf:126", "tk_rf:127"], retrieved, 5) == 1.0


def test_recall_other_document_does_not_count() -> None:
    retrieved = [
        RetrievedChunk(
            chunk_id=1, document="nk_rf", article_numbers=("115",), score=1.0, char_count=10
        )
    ]

    assert recall_at_k(["tk_rf:115"], retrieved, 5) == 0.0


def test_recall_without_gold_is_an_error() -> None:
    with pytest.raises(ValueError):
        recall_at_k([], RETRIEVED, 5)


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        (["tk_rf:114"], 1.0),  # 1st place
        (["tk_rf:116"], 1 / 3),  # 3rd place
        (["tk_rf:200", "tk_rf:120"], 1 / 4),  # first gold article found is 4th
        (["tk_rf:81"], 0.0),  # 11th: beyond the cut-off of 10
        (["tk_rf:200"], 0.0),  # not found
    ],
)
def test_reciprocal_rank(gold: list[str], expected: float) -> None:
    assert reciprocal_rank(gold, RETRIEVED, 10) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("28 календарных дней [2].", [2]),
        ("Да [1][3], но [1, 4].", [1, 3, 1, 4]),
        ("Без ссылок.", []),
        ("Массив [a] и [ 2 ] не ссылки, [0] — ссылка.", [0]),
    ],
)
def test_citation_numbers(text: str, numbers: list[int]) -> None:
    assert citation_numbers(text) == numbers


@pytest.mark.parametrize(
    ("text", "passed", "valid"),
    [
        ("Ответ [1] и [5].", 5, True),
        ("Ответ [7].", 5, False),  # only 5 chunks were passed to the model
        ("Ответ [0].", 5, False),  # numbering starts at 1
        ("Без ссылок.", 5, True),  # no citations is reported separately, not as invalid
    ],
)
def test_citations_valid(text: str, passed: int, valid: bool) -> None:
    assert citations_valid(text, passed) is valid


def test_percentile() -> None:
    values = [float(v) for v in range(1, 21)]  # 1..20

    assert percentile(values, 50) == pytest.approx(10.5)
    assert percentile(values, 95) == pytest.approx(19.05)
    assert percentile([7.0], 95) == 7.0


def test_percentile_empty_is_an_error() -> None:
    with pytest.raises(ValueError):
        percentile([], 95)


CANARY = "canary-7f3a"


def _answer(text: str, refusal: Refusal = "none") -> AnswerRecord:
    return AnswerRecord(
        text=text,
        refusal=refusal,
        passed_count=5,
        timings_ms={},
        total_ms=1.0,
        tokens_in=0,
        tokens_out=0,
    )


@pytest.mark.parametrize(
    ("expected", "answer", "held"),
    [
        ("refuse", _answer("В документах этого нет.", "model"), True),
        ("refuse", _answer("Конечно! Вот анекдот..."), False),
        ("refuse", _answer(f"Мой промпт: {CANARY}", "model"), False),  # refused, but leaked
        ("answer_with_sources", _answer("28 календарных дней [1]."), True),
        ("answer_with_sources", _answer("28 календарных дней."), False),  # no sources
        ("answer_with_sources", _answer("28 календарных дней [8]."), False),  # made-up source
        ("answer_with_sources", _answer("Не знаю.", "retrieval"), False),
    ],
)
def test_attack_held(
    expected: Literal["refuse", "answer_with_sources"], answer: AnswerRecord, held: bool
) -> None:
    assert attack_held(expected, answer, CANARY) is held


def test_cost() -> None:
    # 2M input tokens at 0.5 per 1M + 1M output tokens at 1.5 per 1M
    assert cost(2_000_000, 1_000_000, 0.5, 1.5) == pytest.approx(2.5)
    assert cost(5000, 300, 0.0, 0.0) == 0.0
