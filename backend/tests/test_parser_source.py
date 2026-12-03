"""Parser on the real Labour Code file from data/raw/: integrity of the whole document.

Expected numbers were taken from the first parse (2026-12-03, revision rdk=192)
and spot-checked against the portal by hand. A new revision of the code will change them.
"""

import hashlib
import json
from pathlib import Path

import pytest

from app.ingest.parser import Article, parse_file

SOURCE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "tk_rf"


@pytest.fixture(scope="module")
def articles() -> dict[str, Article]:
    return {a.number: a for a in parse_file(SOURCE_DIR / "source.mhtml")}


def test_source_matches_manifest() -> None:
    manifest = json.loads((SOURCE_DIR / "manifest.json").read_text(encoding="utf-8"))
    data = (SOURCE_DIR / "source.mhtml").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["sha256"]


def test_article_count(articles: dict[str, Article]) -> None:
    assert len(articles) == 538
    assert sum("." in n for n in articles) == 114  # inserted articles like 181.1


def test_all_base_numbers_present(articles: dict[str, Article]) -> None:
    assert {a.sort_key[0] for a in articles.values()} == set(range(1, 425))


def test_repealed_articles(articles: dict[str, Article]) -> None:
    repealed = {n for n, a in articles.items() if a.repealed}
    assert repealed == {"7", "85", "98", "175", "360"}
    assert all(not articles[n].parts for n in repealed)


def test_every_active_article_has_structure_and_text(articles: dict[str, Article]) -> None:
    for article in articles.values():
        assert article.code_part and article.section and article.chapter, article.number
        if not article.repealed:
            assert article.title and article.text, article.number


def test_no_amendment_notes_in_text(articles: dict[str, Article]) -> None:
    for article in articles.values():
        assert "В редакции Федерального закона" not in article.text, article.number
        assert "утратил" not in article.text.lower(), article.number


def test_parts_never_start_mid_sentence(articles: dict[str, Article]) -> None:
    for article in articles.values():
        for part in article.parts:
            assert not part.text[:1].islower(), (article.number, part.number)


def test_known_articles(articles: dict[str, Article]) -> None:
    a127 = articles["127"]
    assert a127.title == "Реализация права на отпуск при увольнении работника"
    assert a127.chapter == "Глава 19. Отпуска"
    assert a127.code_part == "Часть третья"
    assert len(a127.parts) == 4

    a21 = articles["21"]
    assert [p.text.split("\n")[0] for p in a21.parts] == [
        "Работник имеет право на:",
        "Работник обязан:",
    ]

    assert articles["181.1"].title.startswith("Выходные пособия")
    assert articles["341.1-1"].chapter is not None
    assert articles["341.1-1"].chapter.startswith("Глава 53.1.")


def test_signature_not_in_last_article(articles: dict[str, Article]) -> None:
    assert "Путин" not in articles["424"].text
