"""Connect the evaluation harness to the vector search and answer service."""

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.answering import AnswerService
from app.evals.metrics import RetrievedChunk
from app.evals.runner import SystemAnswer
from app.models import Chunk, ChunkEmbedding, Document
from app.retrieval.search import SearchHit


def _record(hit: SearchHit) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=hit.chunk_id,
        document=hit.document_code,
        article_numbers=tuple(hit.article_numbers),
        score=hit.score,
        char_count=len(hit.text),
    )


class BaselineSystem:
    def __init__(self, service: AnswerService) -> None:
        self._service = service

    async def retrieve(self, question: str, k: int) -> list[RetrievedChunk]:
        return [_record(hit) for hit in await self._service.retrieve(question, k)]

    async def answer(self, question: str) -> SystemAnswer:
        result = await self._service.answer(question)
        return SystemAnswer(
            text=result.answer.text,
            refusal=result.answer.refusal,
            retrieved=[_record(hit) for hit in result.retrieved],
            passed_count=len(result.sources),
            timings_ms=result.timings_ms,
            tokens_in=result.answer.tokens_in,
            tokens_out=result.answer.tokens_out,
        )


async def verify_index(
    engine: AsyncEngine, strategy: str, model: str, document_codes: set[str]
) -> dict[str, str | int]:
    """Reject missing or partially indexed documents before producing metrics."""
    statement = (
        select(
            Document.code,
            Document.sha256,
            func.count(Chunk.id),
            func.count(ChunkEmbedding.chunk_id),
        )
        .join(Chunk, Chunk.document_id == Document.id)
        .outerjoin(
            ChunkEmbedding, and_(ChunkEmbedding.chunk_id == Chunk.id, ChunkEmbedding.model == model)
        )
        .where(Chunk.strategy == strategy)
        .group_by(Document.code, Document.sha256)
    )
    async with AsyncSession(engine) as session:
        rows = (await session.execute(statement)).all()
    if not rows or not document_codes <= {row[0] for row in rows}:
        raise ValueError("Required corpus documents are missing for the selected strategy")
    metadata: dict[str, str | int] = {}
    for code, digest, chunks, vectors in rows:
        if chunks != vectors:
            raise ValueError(f"Incomplete vector index for {code}: {vectors}/{chunks}")
        metadata[f"corpus_{code}_sha256"] = digest
        metadata[f"corpus_{code}_chunks"] = chunks
    return metadata
