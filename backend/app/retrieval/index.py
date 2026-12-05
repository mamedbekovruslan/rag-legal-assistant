"""Store dense vectors for existing chunks in independently committed batches."""

from collections.abc import Awaitable, Callable
from math import isfinite

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.models import EMBEDDING_DIMENSIONS, Chunk, ChunkEmbedding

EmbedBatch = Callable[[list[str]], Awaitable[list[list[float]]]]


async def index_chunks(
    engine: AsyncEngine,
    strategy: str,
    model: str,
    embed_batch: EmbedBatch,
    *,
    batch_size: int = 32,
) -> int:
    """Return newly stored vectors. A retry resumes after the last committed batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not model.strip():
        raise ValueError("model identifier must be nonempty")

    indexed = select(ChunkEmbedding.chunk_id).where(
        ChunkEmbedding.chunk_id == Chunk.id, ChunkEmbedding.model == model
    )
    pending = (
        select(Chunk.id, Chunk.text)
        .where(Chunk.strategy == strategy, ~indexed.exists())
        .order_by(Chunk.id)
        .limit(batch_size)
        .with_for_update(read=True)
    )

    total = 0
    while True:
        async with AsyncSession(engine) as session, session.begin():
            chunks = (await session.execute(pending)).all()
            if not chunks:
                return total
            vectors = await embed_batch([row.text for row in chunks])
            _validate_vectors(vectors, len(chunks))
            rows = [
                {"chunk_id": row.id, "model": model, "embedding": vector}
                for row, vector in zip(chunks, vectors, strict=True)
            ]
            statement = (
                insert(ChunkEmbedding)
                .on_conflict_do_nothing(index_elements=["chunk_id", "model"])
                .returning(ChunkEmbedding.chunk_id)
            )
            total += len((await session.scalars(statement, rows)).all())


def _validate_vectors(vectors: list[list[float]], count: int) -> None:
    if len(vectors) != count:
        raise ValueError("embedding provider returned a different number of vectors than requested")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSIONS or not all(
            isfinite(value) and abs(value) <= 3.4028234663852886e38 for value in vector
        ):
            raise ValueError(f"embedding must contain {EMBEDDING_DIMENSIONS} finite float32 values")
        if not any(abs(value) >= 1.401298464324817e-45 for value in vector):
            raise ValueError("embedding must be nonzero for cosine search")
