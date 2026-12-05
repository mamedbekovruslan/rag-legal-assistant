"""Loading into a real Postgres: first load, re-runs, a changed source, a failure in the middle.

Needs TEST_DATABASE_URL (see docker-compose.yml, service db-test; CI sets it). Skipped without it.
The tables in that database are dropped and created again for every test.
"""

import dataclasses
import json
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from app.db import get_engine
from app.evals.baseline import verify_index
from app.ingest.chunking import ByArticle, FixedSize, Strategy, chunk_articles
from app.ingest.chunking import Chunk as ChunkData
from app.ingest.loader import IngestError, Outcome, Source, read_source, run, summarize
from app.ingest.parser import Article as ParsedArticle
from app.main import create_app
from app.models import Article, Base, Chunk, ChunkEmbedding, Document
from app.retrieval.index import index_chunks
from app.retrieval.search import search_chunks

SOURCE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "tk_rf"
ARTICLE = ByArticle(max_chars=2000)
FIXED = FixedSize(size=1000, overlap=200)


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture(scope="module")
def source() -> Source:
    return read_source(SOURCE_DIR)


async def counts(engine: AsyncEngine) -> dict[str, int]:
    """Row counts: documents, articles and chunks per strategy."""
    async with AsyncSession(engine) as s:
        result = {
            "documents": await s.scalar(select(func.count()).select_from(Document)) or 0,
            "articles": await s.scalar(select(func.count()).select_from(Article)) or 0,
        }
        rows = await s.execute(select(Chunk.strategy, func.count()).group_by(Chunk.strategy))
        result.update({strategy: n for strategy, n in rows})
    return result


async def load(engine: AsyncEngine, source: Source, *strategies: Strategy) -> Outcome:
    return (await run(engine, source, strategies)).outcome


# --- source files (no database) -------------------------------------------------------------


def test_read_source() -> None:
    source = read_source(SOURCE_DIR)
    assert source.code == "tk_rf"
    assert source.title.startswith("Трудовой кодекс")
    assert source.sha256 == source.manifest["sha256"]


def test_read_source_rejects_file_not_matching_manifest(tmp_path: Path) -> None:
    shutil.copy(SOURCE_DIR / "source.mhtml", tmp_path / "source.mhtml")
    manifest = json.loads((SOURCE_DIR / "manifest.json").read_text(encoding="utf-8"))
    manifest["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(IngestError, match="SHA-256"):
        read_source(tmp_path)


# --- database -------------------------------------------------------------------------------


async def test_first_load(engine: AsyncEngine, source: Source) -> None:
    assert await load(engine, source, ARTICLE, FIXED) is Outcome.CREATED

    assert await counts(engine) == {
        "documents": 1,
        "articles": 538,
        "article-2000": 747,
        "fixed-1000-200": 1052,
    }
    async with AsyncSession(engine) as s:
        repealed = set(await s.scalars(select(Article.number).where(Article.repealed)))
        numbers = set(await s.scalars(select(Article.number)))
        used = set(await s.scalars(select(func.unnest(Chunk.article_numbers))))
    assert repealed == {"7", "85", "98", "175", "360"}
    assert used <= numbers  # every chunk points to a stored article
    assert not used & repealed  # repealed articles give no chunks


async def test_second_run_changes_nothing(engine: AsyncEngine, source: Source) -> None:
    await load(engine, source, ARTICLE)
    before = await counts(engine)

    assert await load(engine, source, ARTICLE) is Outcome.UNCHANGED
    assert await counts(engine) == before


async def test_new_strategy_is_added_without_touching_others(
    engine: AsyncEngine, source: Source
) -> None:
    await load(engine, source, ARTICLE)
    async with AsyncSession(engine) as s:
        ids_before = set(await s.scalars(select(Chunk.id)))

    result = await run(engine, source, [ARTICLE, FIXED])

    assert result.outcome is Outcome.EXTENDED
    assert result.added == ["fixed-1000-200"]
    async with AsyncSession(engine) as s:
        article_ids = set(await s.scalars(select(Chunk.id).where(Chunk.strategy == ARTICLE.id)))
    assert article_ids == ids_before
    assert (await counts(engine))["fixed-1000-200"] == 1052


async def test_changed_source_replaces_data(engine: AsyncEngine, source: Source) -> None:
    await load(engine, source, ARTICLE)
    before = await counts(engine)
    changed = dataclasses.replace(source, sha256="f" * 64)

    assert await load(engine, changed, ARTICLE) is Outcome.REPLACED

    assert await counts(engine) == before  # replaced, not added on top
    async with AsyncSession(engine) as s:
        assert await s.scalar(select(Document.sha256)) == "f" * 64


async def test_failure_in_the_middle_keeps_previous_state(
    engine: AsyncEngine, source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    await load(engine, source, ARTICLE, FIXED)
    before = await counts(engine)

    def failing(articles: list[ParsedArticle], strategy: Strategy) -> list[ChunkData]:
        if strategy == FIXED:  # the second strategy: articles and the first one are written
            raise RuntimeError("boom")
        return chunk_articles(articles, strategy)

    monkeypatch.setattr("app.ingest.loader.chunk_articles", failing)
    changed = dataclasses.replace(source, sha256="f" * 64)

    with pytest.raises(RuntimeError, match="boom"):
        await load(engine, changed, ARTICLE, FIXED)

    assert await counts(engine) == before
    async with AsyncSession(engine) as s:
        assert await s.scalar(select(Document.sha256)) == source.sha256


async def test_summary(engine: AsyncEngine, source: Source) -> None:
    await load(engine, source, ARTICLE)

    summary = await summarize(engine, "tk_rf")

    assert summary.articles == 538
    assert summary.repealed == 5
    [stats] = summary.strategies
    assert stats.strategy == "article-2000"
    assert stats.chunks == 747
    assert 0 < stats.min_chars <= stats.median_chars <= stats.max_chars <= 2000


async def test_index_reuses_vectors_and_replaces_them_with_source(
    engine: AsyncEngine, source: Source
) -> None:
    batch_sizes: list[int] = []

    async def embed(texts: list[str]) -> list[list[float]]:
        batch_sizes.append(len(texts))
        return [[1.0] + [0.0] * 1023 for _ in texts]

    await load(engine, source, ARTICLE)
    with pytest.raises(ValueError, match="Incomplete vector index"):
        await verify_index(engine, ARTICLE.id, "fake-model", {"tk_rf"})
    assert await index_chunks(engine, ARTICLE.id, "fake-model", embed, batch_size=100) == 747
    assert await verify_index(engine, ARTICLE.id, "fake-model", {"tk_rf"}) == {
        "corpus_tk_rf_sha256": source.sha256,
        "corpus_tk_rf_chunks": 747,
    }
    assert await index_chunks(engine, ARTICLE.id, "fake-model", embed, batch_size=100) == 0
    assert sum(batch_sizes) == 747
    assert max(batch_sizes) == 100

    changed = dataclasses.replace(source, sha256="f" * 64)
    assert await load(engine, changed, ARTICLE) is Outcome.REPLACED
    async with AsyncSession(engine) as s:
        assert await s.scalar(select(func.count()).select_from(ChunkEmbedding)) == 0
    assert await index_chunks(engine, ARTICLE.id, "fake-model", embed, batch_size=100) == 747
    async with AsyncSession(engine) as s:
        assert await s.scalar(select(func.count()).select_from(ChunkEmbedding)) == 747


async def test_index_rejects_invalid_batch(engine: AsyncEngine, source: Source) -> None:
    async def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 1023, [1.0]]

    await load(engine, source, ARTICLE)
    with pytest.raises(ValueError, match="1024"):
        await index_chunks(engine, ARTICLE.id, "fake-model", embed, batch_size=2)
    async with AsyncSession(engine) as s:
        assert await s.scalar(select(func.count()).select_from(ChunkEmbedding)) == 0


async def test_vector_search_ranks_and_filters_chunks(engine: AsyncEngine, source: Source) -> None:
    query_vector = [1.0, 0.0] + [0.0] * 1022
    other_vector = [0.0, 1.0] + [0.0] * 1022
    await load(engine, source, ARTICLE, FIXED)
    async with AsyncSession(engine) as s, s.begin():
        for strategy, model, vector in (
            (ARTICLE.id, "model-a", other_vector),
            (ARTICLE.id, "model-a", query_vector),
            (ARTICLE.id, "model-b", query_vector),
            (FIXED.id, "model-a", query_vector),
        ):
            chunk_id = await s.scalar(
                select(Chunk.id)
                .where(Chunk.strategy == strategy, ~Chunk.id.in_(select(ChunkEmbedding.chunk_id)))
                .order_by(Chunk.id)
                .limit(1)
            )
            assert chunk_id is not None
            s.add(ChunkEmbedding(chunk_id=chunk_id, model=model, embedding=vector))

    hits = await search_chunks(engine, ARTICLE.id, "model-a", query_vector, limit=10)
    assert len(hits) == 2
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.0])
    assert hits[0].document_code == "tk_rf"
    assert hits[0].article_numbers
    assert hits[0].text
    assert await search_chunks(engine, ARTICLE.id, "unknown", query_vector, limit=10) == []


async def test_chunk_endpoint_returns_original_text(engine: AsyncEngine, source: Source) -> None:
    await load(engine, source, ARTICLE)
    async with AsyncSession(engine) as session:
        chunk = await session.scalar(select(Chunk).order_by(Chunk.id).limit(1))
    assert chunk is not None
    app = create_app()
    app.dependency_overrides[get_engine] = lambda: engine
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/chunks/{chunk.id}")
        assert (await client.get("/chunks/2147483647")).status_code == 404
        assert (await client.get("/chunks/2147483648")).status_code == 422
    assert response.status_code == 200
    assert response.json()["text"] == chunk.text
    assert response.json()["article_numbers"] == chunk.article_numbers
    assert response.json()["document_code"] == "tk_rf"
