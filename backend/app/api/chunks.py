"""Resolve a citation to the text and metadata of the original fragment."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.db import get_engine
from app.models import Chunk, Document

router = APIRouter(tags=["sources"])


class ChunkResponse(BaseModel):
    id: int
    document_code: str
    document_title: str
    strategy: str
    article_numbers: list[str]
    code_part: str | None
    section: str | None
    chapter: str | None
    part_from: int | None
    part_to: int | None
    text: str


@router.get("/chunks/{chunk_id}")
async def get_chunk(
    chunk_id: Annotated[int, Path(ge=1, le=2_147_483_647)],
    engine: Annotated[AsyncEngine, Depends(get_engine)],
) -> ChunkResponse:
    query = (
        select(Chunk, Document.code, Document.title)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.id == chunk_id)
    )
    async with AsyncSession(engine) as session:
        row = (await session.execute(query)).one_or_none()
        if row is None:
            raise HTTPException(404, "Source fragment not found")
        chunk, code, title = row
        return ChunkResponse(
            id=chunk.id,
            document_code=code,
            document_title=title,
            strategy=chunk.strategy,
            article_numbers=chunk.article_numbers,
            code_part=chunk.code_part,
            section=chunk.section,
            chapter=chunk.chapter,
            part_from=chunk.part_from,
            part_to=chunk.part_to,
            text=chunk.text,
        )
