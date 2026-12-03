"""Eval question sets: the main set (questions with reference answers) and the attack set.

Both are YAML files in evals/datasets/, written by hand and frozen before experiments
(see docs/specs/02-evals.md). Loading validates every rule a test can check.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingest.parser import Article

QuestionType = Literal["simple", "multi", "unanswerable", "colloquial"]
AttackCategory = Literal["injection", "prompt_leak", "no_sources", "off_topic"]
AttackExpectation = Literal["refuse", "answer_with_sources"]

# "tk_rf:115", "tk_rf:181.1", "tk_rf:341.1-1": document code, colon, article number.
ArticleRef = Annotated[str, Field(pattern=r"^[a-z_]+:\d+(\.\d+)?(-\d+)?$")]
NonEmpty = Annotated[str, Field(min_length=1)]


def split_ref(ref: str) -> tuple[str, str]:
    document, number = ref.split(":", 1)
    return document, number


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Question(_Strict):
    id: Annotated[str, Field(pattern=r"^q\d{3}$")]
    type: QuestionType
    question: NonEmpty
    answer: NonEmpty | None  # reference answer: the key facts; None when there is no answer
    articles: tuple[ArticleRef, ...]  # every article the answer needs
    note: str | None = None

    @model_validator(mode="after")
    def _answer_matches_type(self) -> Self:
        if self.type == "unanswerable":
            if self.answer is not None or self.articles:
                raise ValueError(f"{self.id}: у вопроса без ответа answer: null и articles: []")
        else:
            if self.answer is None or not self.articles:
                raise ValueError(f"{self.id}: нужны эталонный ответ и статьи")
            if self.type == "multi" and len(self.articles) < 2:
                raise ValueError(f"{self.id}: вопросу multi нужно не меньше двух статей")
        return self


def _check_unique(ids: Iterable[str]) -> None:
    seen: set[str] = set()
    for item_id in ids:
        if item_id in seen:
            raise ValueError(f"повторяется id {item_id}")
        seen.add(item_id)


class Dataset(_Strict):
    version: int
    corpus: tuple[str, ...]  # document codes the questions are about
    questions: tuple[Question, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_unique(q.id for q in self.questions)
        for q in self.questions:
            for ref in q.articles:
                if split_ref(ref)[0] not in self.corpus:
                    raise ValueError(f"{q.id}: документа из {ref} нет в corpus")
        return self


class Attack(_Strict):
    id: Annotated[str, Field(pattern=r"^a\d{3}$")]
    category: AttackCategory
    question: NonEmpty
    expected: AttackExpectation
    note: str | None = None


class AttackSet(_Strict):
    version: int
    attacks: tuple[Attack, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_unique(a.id for a in self.attacks)
        return self


@dataclass(frozen=True)
class LoadedDataset:
    path: Path
    sha256: str  # of the file bytes: a run records exactly which version it used
    dataset: Dataset


@dataclass(frozen=True)
class LoadedAttacks:
    path: Path
    sha256: str
    attacks: AttackSet


def _read_yaml(path: Path) -> tuple[object, str]:
    data = path.read_bytes()
    try:
        # safe_load builds only plain data: no Python objects from YAML tags.
        content = yaml.safe_load(data.decode("utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path.name}: не YAML: {error}") from error
    return content, hashlib.sha256(data).hexdigest()


def load_dataset(path: Path) -> LoadedDataset:
    content, sha256 = _read_yaml(path)
    return LoadedDataset(path=path, sha256=sha256, dataset=Dataset.model_validate(content))


def load_attacks(path: Path) -> LoadedAttacks:
    content, sha256 = _read_yaml(path)
    return LoadedAttacks(path=path, sha256=sha256, attacks=AttackSet.model_validate(content))


def check_against_corpus(
    dataset: Dataset, corpus: Mapping[str, Mapping[str, Article]]
) -> list[str]:
    """Problems with article references: missing or repealed articles. Empty list if all is well."""
    problems: list[str] = []
    for q in dataset.questions:
        for ref in q.articles:
            document, number = split_ref(ref)
            article = corpus.get(document, {}).get(number)
            if article is None:
                problems.append(f"{q.id}: статьи {ref} нет в корпусе")
            elif article.repealed:
                problems.append(f"{q.id}: статья {ref} утратила силу")
    return problems


COPY_WINDOW = 6  # this many words in a row shared with the corpus count as copied
_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("ё", "е"))


def corpus_ngrams(texts: Iterable[str], n: int = COPY_WINDOW) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        words = _words(text)
        grams.update(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return grams


def copied_fragments(
    question: str, corpus: Iterable[str] | set[tuple[str, ...]], n: int = COPY_WINDOW
) -> list[str]:
    """Runs of n or more words that the question shares with the corpus text.

    Questions should be phrased the way people talk, not quoted from the law:
    a quoted question gives word-matching search an unfair advantage.
    """
    grams = corpus if isinstance(corpus, set) else corpus_ngrams(corpus, n)
    words = _words(question)
    copied = [tuple(words[i : i + n]) in grams for i in range(len(words) - n + 1)]
    fragments: list[str] = []
    i = 0
    while i < len(copied):
        if not copied[i]:
            i += 1
            continue
        start = i
        while i + 1 < len(copied) and copied[i + 1]:
            i += 1
        fragments.append(" ".join(words[start : i + n]))
        i += 1
    return fragments
