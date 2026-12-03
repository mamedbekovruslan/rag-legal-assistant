"""Chunking tests: small hand-made articles plus invariants on the real Labour Code."""

import itertools
from pathlib import Path

import pytest

from app.ingest.chunking import (
    ByArticle,
    Chunk,
    FixedSize,
    chunk_articles,
    parse_strategy,
)
from app.ingest.parser import Article, Part, parse_file

SOURCE = Path(__file__).resolve().parents[2] / "data" / "raw" / "tk_rf" / "source.mhtml"


def article(number: str, *parts: str, title: str = "Название", repealed: bool = False) -> Article:
    return Article(
        number=number,
        title=title,
        code_part="Часть третья",
        section="Раздел V. Время отдыха",
        chapter="Глава 19. Отпуска",
        repealed=repealed,
        parts=tuple(Part(number=i, text=t) for i, t in enumerate(parts, start=1)),
    )


def squash(text: str) -> str:
    return " ".join(text.split())


# --- strategy ids -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy_id", "expected"),
    [
        ("fixed-1000-200", FixedSize(size=1000, overlap=200)),
        ("article-2000", ByArticle(max_chars=2000, with_header=False)),
        ("article_header-2000", ByArticle(max_chars=2000, with_header=True)),
    ],
)
def test_strategy_id_round_trip(strategy_id: str, expected: FixedSize | ByArticle) -> None:
    assert parse_strategy(strategy_id) == expected
    assert expected.id == strategy_id


@pytest.mark.parametrize("bad", ["fixed-100", "fixed-100-100", "article-0", "semantic-500", ""])
def test_bad_strategy_id(bad: str) -> None:
    with pytest.raises(ValueError, match="strategy"):
        parse_strategy(bad)


# --- by article ---------------------------------------------------------------------------


def test_short_article_is_one_chunk_with_metadata() -> None:
    chunks = chunk_articles([article("127", "Часть один.", "Часть два.")], ByArticle(2000))
    assert len(chunks) == 1
    c = chunks[0]
    assert c.text == "Часть один.\nЧасть два."
    assert c.article_numbers == ("127",)
    assert (c.part_from, c.part_to) == (None, None)  # whole article
    assert c.chapter == "Глава 19. Отпуска"
    assert c.ordinal == 0


def test_header_is_prepended_and_not_counted_in_limit() -> None:
    a = article("127", "А" * 50, title="Реализация права на отпуск при увольнении работника")
    (c,) = chunk_articles([a], ByArticle(50, with_header=True))
    assert c.text == (
        "Глава 19. Отпуска. Статья 127. Реализация права на отпуск при увольнении работника\n"
        + "А" * 50
    )


def test_long_article_is_split_by_parts() -> None:
    a = article("81", "п" * 40, "в" * 40, "т" * 40)
    chunks = chunk_articles([a], ByArticle(90))
    assert [(c.part_from, c.part_to) for c in chunks] == [(1, 2), (3, 3)]
    assert all(c.article_numbers == ("81",) for c in chunks)


def test_part_longer_than_limit_is_split_by_sentences() -> None:
    sentence = "Слово " * 9 + "конец."  # 60 chars
    a = article("5", " ".join([sentence] * 4))
    chunks = chunk_articles([a], ByArticle(130))
    assert len(chunks) == 2
    assert all(len(c.text) <= 130 for c in chunks)
    assert all((c.part_from, c.part_to) == (1, 1) for c in chunks)
    assert squash(" ".join(c.text for c in chunks)) == squash(a.text)


def test_repealed_articles_and_parts_give_no_chunks() -> None:
    articles = [
        article("7", repealed=True, title=""),
        Article(
            number="59",
            title="Срочный трудовой договор",
            code_part=None,
            section=None,
            chapter=None,
            repealed=False,
            parts=(Part(1, "Первая."), Part(2, "", repealed=True), Part(3, "Третья.")),
        ),
    ]
    chunks = chunk_articles(articles, ByArticle(2000))
    assert [(c.article_numbers, c.text) for c in chunks] == [(("59",), "Первая.\nТретья.")]


def test_ordinals_are_sequential() -> None:
    chunks = chunk_articles([article("1", "a" * 30), article("2", "b" * 30)], ByArticle(2000))
    assert [c.ordinal for c in chunks] == [0, 1]


# --- fixed size ---------------------------------------------------------------------------


def test_fixed_includes_article_headings_and_tracks_articles() -> None:
    articles = [article(str(n), f"Текст статьи номер {n}. " * 5) for n in range(1, 6)]
    chunks = chunk_articles(articles, FixedSize(size=200, overlap=50))
    assert chunks[0].text.startswith("Статья 1. Название\nТекст статьи номер 1.")
    covered = [n for c in chunks for n in c.article_numbers]
    assert set(covered) == {"1", "2", "3", "4", "5"}
    assert any(len(c.article_numbers) > 1 for c in chunks)  # windows cross article borders
    assert all((c.part_from, c.part_to) == (None, None) for c in chunks)


def test_fixed_does_not_cut_words_and_overlaps() -> None:
    # Unique words: a repeated word would make any overlap length look valid.
    articles = [
        article(str(n), " ".join(f"слово{n}x{i}" for i in range(40)), title="Название")
        for n in range(1, 4)
    ]
    whole_words = {w for a in articles for w in f"Статья {a.number}. {a.title}\n{a.text}".split()}
    chunks = chunk_articles(articles, FixedSize(size=100, overlap=30))
    for c in chunks:
        assert len(c.text) <= 100
        assert c.text == c.text.strip()
        assert set(c.text.split()) <= whole_words  # no word cut in half
    for prev, nxt in itertools.pairwise(chunks):
        shared = _shared_prefix_suffix(prev.text, nxt.text)
        assert 0 < shared <= 30


def _shared_prefix_suffix(prev: str, nxt: str) -> int:
    """Length of the longest suffix of `prev` that is a prefix of `nxt`."""
    for k in range(min(len(prev), len(nxt)), 0, -1):
        if prev.endswith(nxt[:k]):
            return k
    return 0


# --- invariants on the real code ------------------------------------------------------------


@pytest.fixture(scope="module")
def real_articles() -> list[Article]:
    return parse_file(SOURCE)


STRATEGIES = [FixedSize(1000, 200), ByArticle(2000), ByArticle(2000, with_header=True)]


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.id)
def test_real_code_invariants(
    real_articles: list[Article], strategy: FixedSize | ByArticle
) -> None:
    chunks = chunk_articles(real_articles, strategy)
    assert chunks
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.article_numbers for c in chunks)
    assert all(c.text.strip() for c in chunks)
    if isinstance(strategy, FixedSize):
        assert all(len(c.text) <= strategy.size for c in chunks)
    else:
        assert all(len(_body(c, strategy)) <= strategy.max_chars for c in chunks)
        assert all(len(c.article_numbers) == 1 for c in chunks)
    assert chunk_articles(real_articles, strategy) == chunks  # deterministic


def _body(c: Chunk, strategy: ByArticle) -> str:
    return c.text.split("\n", 1)[1] if strategy.with_header else c.text


def test_real_code_article_chunks_rebuild_article_text(real_articles: list[Article]) -> None:
    chunks = chunk_articles(real_articles, ByArticle(2000))
    by_article: dict[str, list[str]] = {}
    for c in chunks:
        by_article.setdefault(c.article_numbers[0], []).append(c.text)
    for a in real_articles:
        if a.repealed:
            assert a.number not in by_article
        else:
            assert squash(" ".join(by_article[a.number])) == squash(a.text), a.number
