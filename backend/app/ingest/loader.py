"""Store a parsed and chunked document in the database, without duplicates.

What happens on a run (docs/specs/01-ingestion.md):
- the document is new -> load articles and chunks of every strategy;
- same SHA-256, all strategies already there -> nothing changes;
- same SHA-256, some strategies missing -> add chunks of the missing ones only;
- the source file has changed -> delete the document (its articles and chunks go with it)
  and load it again.

Each run is one transaction: an error in the middle leaves the database as it was.
"""

import hashlib
import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.ingest import parser
from app.ingest.chunking import Strategy, chunk_articles
from app.models import Article, Chunk, Document

SOURCE_FILE = "source.mhtml"
MANIFEST_FILE = "manifest.json"


class IngestError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    """One document folder in data/raw: the original file and its manifest."""

    code: str
    title: str
    manifest: dict[str, Any]
    sha256: str
    path: Path


def read_source(folder: Path) -> Source:
    """Read the manifest and check that the file is the one it describes."""
    try:
        manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
        data = (folder / SOURCE_FILE).read_bytes()
    except (OSError, ValueError) as e:
        raise IngestError(f"cannot read source in {folder}: {e}") from e
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != manifest.get("sha256"):
        raise IngestError(
            f"{folder / SOURCE_FILE}: SHA-256 does not match {MANIFEST_FILE}. "
            "The file was changed or damaged; download it again with scripts/fetch_source.py."
        )
    return Source(
        code=manifest["code"],
        title=manifest["title"],
        manifest=manifest,
        sha256=sha256,
        path=folder / SOURCE_FILE,
    )


class Outcome(StrEnum):
    CREATED = "загружен впервые"
    REPLACED = "исходник изменился, загружен заново"
    EXTENDED = "добавлены новые стратегии нарезки"
    UNCHANGED = "без изменений"


@dataclass(frozen=True)
class Result:
    outcome: Outcome
    added: list[str]  # strategy ids whose chunks were written in this run


async def run(engine: AsyncEngine, source: Source, strategies: Sequence[Strategy]) -> Result:
    """Load one document in a single transaction."""
    async with AsyncSession(engine) as session, session.begin():
        return await ingest(session, source, strategies)


async def ingest(session: AsyncSession, source: Source, strategies: Sequence[Strategy]) -> Result:
    strategies = list({s.id: s for s in strategies}.values())  # drop repeats, keep order
    # FOR UPDATE: a second run of the command waits here until this one has finished.
    doc = await session.scalar(
        select(Document).where(Document.code == source.code).with_for_update()
    )

    if doc is not None and doc.sha256 == source.sha256:
        existing = set(
            await session.scalars(
                select(Chunk.strategy).where(Chunk.document_id == doc.id).distinct()
            )
        )
        missing = [s for s in strategies if s.id not in existing]
        if not missing:
            return Result(Outcome.UNCHANGED, [])
        articles = parser.parse_file(source.path)
        await _insert_chunks(session, doc.id, articles, missing)
        return Result(Outcome.EXTENDED, [s.id for s in missing])

    outcome = Outcome.CREATED
    if doc is not None:
        # ON DELETE CASCADE removes the document's articles and chunks too.
        await session.execute(delete(Document).where(Document.id == doc.id))
        outcome = Outcome.REPLACED

    articles = parser.parse_file(source.path)
    inserted = await session.execute(
        insert(Document)
        .values(
            code=source.code, title=source.title, manifest=source.manifest, sha256=source.sha256
        )
        .returning(Document.id)
    )
    doc_id = inserted.scalar_one()
    await session.execute(
        insert(Article),
        [
            {
                "document_id": doc_id,
                "ordinal": i,
                "number": a.number,
                "title": a.title,
                "code_part": a.code_part,
                "section": a.section,
                "chapter": a.chapter,
                "repealed": a.repealed,
                "parts": [asdict(p) for p in a.parts],
            }
            for i, a in enumerate(articles)
        ],
    )
    await _insert_chunks(session, doc_id, articles, strategies)
    return Result(outcome, [s.id for s in strategies])


async def _insert_chunks(
    session: AsyncSession,
    doc_id: int,
    articles: list[parser.Article],
    strategies: Sequence[Strategy],
) -> None:
    for strategy in strategies:
        chunks = chunk_articles(articles, strategy)
        await session.execute(
            insert(Chunk),
            [
                {
                    "document_id": doc_id,
                    "strategy": c.strategy,
                    "ordinal": c.ordinal,
                    "text": c.text,
                    "article_numbers": list(c.article_numbers),
                    "part_from": c.part_from,
                    "part_to": c.part_to,
                    "code_part": c.code_part,
                    "section": c.section,
                    "chapter": c.chapter,
                    "char_count": c.char_count,
                }
                for c in chunks
            ],
        )


# --- summary --------------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    chunks: int
    min_chars: int
    median_chars: int
    max_chars: int


@dataclass(frozen=True)
class Summary:
    code: str
    articles: int
    repealed: int
    strategies: list[StrategyStats]


async def summarize(engine: AsyncEngine, code: str) -> Summary:
    """What is stored for a document now, read back from the database."""
    async with AsyncSession(engine) as s:
        doc_id = await s.scalar(select(Document.id).where(Document.code == code))
        if doc_id is None:
            raise IngestError(f"document {code!r} is not loaded")
        articles = await s.scalar(
            select(func.count()).select_from(Article).where(Article.document_id == doc_id)
        )
        repealed = await s.scalar(
            select(func.count())
            .select_from(Article)
            .where(Article.document_id == doc_id, Article.repealed)
        )
        rows = await s.execute(
            select(Chunk.strategy, Chunk.char_count).where(Chunk.document_id == doc_id)
        )
        lengths: dict[str, list[int]] = {}
        for strategy, n in rows:
            lengths.setdefault(strategy, []).append(n)
    return Summary(
        code=code,
        articles=articles or 0,
        repealed=repealed or 0,
        strategies=[
            StrategyStats(
                strategy=name,
                chunks=len(ns),
                min_chars=min(ns),
                median_chars=round(statistics.median(ns)),
                max_chars=max(ns),
            )
            for name, ns in sorted(lengths.items())
        ],
    )


def format_summary(summary: Summary, result: Result) -> str:
    lines = [
        f"{summary.code}: {result.outcome}",
        f"  статей: {summary.articles}, из них утратили силу: {summary.repealed}",
        "  фрагменты (длина в символах: мин / медиана / макс):",
    ]
    for st in summary.strategies:
        mark = "  (новые)" if st.strategy in result.added else ""
        lines.append(
            f"    {st.strategy:<22} {st.chunks:>5} шт."
            f"  {st.min_chars} / {st.median_chars} / {st.max_chars}{mark}"
        )
    return "\n".join(lines)
