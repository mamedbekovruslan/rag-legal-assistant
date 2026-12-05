"""Database tables as SQLAlchemy models: documents, their articles and chunks.

The migration in migrations/versions creates the same tables; `alembic check` compares the two.
"""

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import ARRAY, DateTime, ForeignKey, Index, MetaData, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    # Predictable constraint names, so migrations can refer to them (e.g. to drop one later).
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class Document(Base):
    """One source file, e.g. the Labour Code; `sha256` tells whether the file has changed."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(Text, unique=True)  # "tk_rf", the folder name in data/raw
    title: Mapped[str] = mapped_column(Text)
    manifest: Mapped[dict[str, Any]] = mapped_column(JSONB)  # manifest.json as is
    sha256: Mapped[str] = mapped_column(Text)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Article(Base):
    __tablename__ = "articles"
    __table_args__ = (UniqueConstraint("document_id", "number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    ordinal: Mapped[int]  # position in the document; sorts "181.1" right after "181"
    number: Mapped[str] = mapped_column(Text)  # "127", "181.1", "341.1-1"
    title: Mapped[str] = mapped_column(Text)
    code_part: Mapped[str | None] = mapped_column(Text)
    section: Mapped[str | None] = mapped_column(Text)
    chapter: Mapped[str | None] = mapped_column(Text)
    repealed: Mapped[bool]
    # [{"number": 1, "text": "...", "repealed": false}, ...]
    parts: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)


class Chunk(Base):
    """A piece of text that retrieval returns. One row per chunk per chunking strategy."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "strategy", "ordinal"),
        Index("ix_chunks_strategy", "strategy"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    strategy: Mapped[str] = mapped_column(Text)  # "fixed-1000-200", "article-2000", ...
    ordinal: Mapped[int]  # position within the document and strategy, from 0
    text: Mapped[str] = mapped_column(Text)
    # Article numbers, not ids: evals refer to articles by number. Several only for fixed windows.
    article_numbers: Mapped[list[str]] = mapped_column(ARRAY(Text))
    part_from: Mapped[int | None]
    part_to: Mapped[int | None]
    code_part: Mapped[str | None] = mapped_column(Text)
    section: Mapped[str | None] = mapped_column(Text)
    chapter: Mapped[str | None] = mapped_column(Text)
    char_count: Mapped[int]


EMBEDDING_DIMENSIONS = 1024  # Dense vectors from bge-m3.


class ChunkEmbedding(Base):
    """One dense vector per chunk and model identifier."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        Index(
            "ix_chunk_embeddings_cosine",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
