"""The real main question set evals/datasets/tk_rf_v1.yaml against the real Labour Code.

Checks the rules from docs/specs/02-evals.md: proportions of question types, every referenced
article exists and is in force, no question is copied from the law. The set is frozen after
review: its hash is pinned here, and a fix goes into a new version (tk_rf_v2.yaml).
"""

from collections import Counter
from pathlib import Path

import pytest

from app.evals.dataset import (
    LoadedDataset,
    check_against_corpus,
    copied_fragments,
    corpus_ngrams,
    load_dataset,
)
from app.ingest.parser import Article, parse_file

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evals" / "datasets" / "tk_rf_v1.yaml"
SOURCE = ROOT / "data" / "raw" / "tk_rf" / "source.mhtml"

FROZEN_SHA256 = "49588374cc03c8a2da986350675a73c9bdf9e3fe2f80f41c0fb7437f297af57b"


@pytest.fixture(scope="module")
def loaded() -> LoadedDataset:
    return load_dataset(DATASET)


@pytest.fixture(scope="module")
def articles() -> dict[str, Article]:
    return {a.number: a for a in parse_file(SOURCE)}


def test_dataset_is_frozen(loaded: LoadedDataset) -> None:
    assert loaded.sha256 == FROZEN_SHA256, (
        "tk_rf_v1.yaml изменился после согласования: исправления — новой версией файла"
    )


def test_proportions(loaded: LoadedDataset) -> None:
    counts = Counter(q.type for q in loaded.dataset.questions)
    assert counts == {"simple": 48, "multi": 16, "unanswerable": 12, "colloquial": 4}


def test_ids_are_sequential(loaded: LoadedDataset) -> None:
    ids = [q.id for q in loaded.dataset.questions]
    assert ids == [f"q{i:03d}" for i in range(1, len(ids) + 1)]


def test_questions_are_unique(loaded: LoadedDataset) -> None:
    texts = [q.question.strip().lower() for q in loaded.dataset.questions]
    assert len(set(texts)) == len(texts)


def test_articles_exist_and_in_force(loaded: LoadedDataset, articles: dict[str, Article]) -> None:
    assert check_against_corpus(loaded.dataset, {"tk_rf": articles}) == []


def test_questions_not_copied_from_law(loaded: LoadedDataset, articles: dict[str, Article]) -> None:
    grams = corpus_ngrams(a.text for a in articles.values())
    copied = {
        q.id: fragments
        for q in loaded.dataset.questions
        if (fragments := copied_fragments(q.question, grams))
    }
    assert copied == {}
