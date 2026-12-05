"""Search previously indexed chunks with cosine distance."""

from dataclasses import dataclass

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Float, literal, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.models import EMBEDDING_DIMENSIONS, Chunk, ChunkEmbedding, Document
from app.retrieval.index import validate_vectors


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    document_code: str
    article_numbers: list[str]
    text: str
    score: float


async def search_chunks(
    engine: AsyncEngine, strategy: str, model: str, vector: list[float], *, limit: int
) -> list[SearchHit]:
    if limit < 1:
        raise ValueError("limit must be positive")
    validate_vectors([vector], 1)
    distance = ChunkEmbedding.embedding.op("<=>", return_type=Float)(
        literal(vector, type_=VECTOR(EMBEDDING_DIMENSIONS))
    )
    statement = (
        select(
            Chunk.id, Document.code, Chunk.article_numbers, Chunk.text, distance.label("distance")
        )
        .select_from(ChunkEmbedding)
        .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
        .join(Document, Document.id == Chunk.document_id)
        .where(ChunkEmbedding.model == model, Chunk.strategy == strategy)
        .order_by(distance)
        .limit(limit)
    )
    async with AsyncSession(engine) as session:
        rows = (await session.execute(statement)).all()
    return [
        SearchHit(row.id, row.code, row.article_numbers, row.text, 1.0 - row.distance)
        for row in rows
    ]
