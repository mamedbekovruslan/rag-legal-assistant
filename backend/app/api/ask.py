"""One-shot answers and diagnostics."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from app.answering import AnswerService, EmbeddingUnavailable, ProviderNotConfigured
from app.evals.metrics import Refusal
from app.generation import MAX_QUESTION_CHARS, GenerationError

router = APIRouter(tags=["answers"])
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]


class SourceRef(BaseModel):
    number: int
    chunk_id: int
    document_code: str
    article_numbers: list[str]


class RetrievedRef(BaseModel):
    chunk_id: int
    document_code: str
    article_numbers: list[str]
    score: float
    char_count: int


class AskResponse(BaseModel):
    answer: str
    refusal: Refusal
    sources: list[SourceRef]
    retrieved: list[RetrievedRef]
    timings_ms: dict[str, float]
    tokens_in: int
    tokens_out: int
    cost: float


def get_answer_service(request: Request) -> AnswerService:
    service: AnswerService = request.app.state.answer_service
    return service


@router.post("/ask")
async def ask(
    body: AskRequest, service: Annotated[AnswerService, Depends(get_answer_service)]
) -> AskResponse:
    try:
        result = await service.answer(body.question)
    except ProviderNotConfigured:
        raise HTTPException(503, "Model provider is not configured") from None
    except EmbeddingUnavailable:
        raise HTTPException(503, "Embedding model is unavailable") from None
    except GenerationError:
        raise HTTPException(502, "Model could not produce a valid answer") from None

    answer = result.answer
    logger.info(
        "ask refusal=%s retrieved_ids=%s timings_ms=%s tokens_in=%d tokens_out=%d cost=%.6f",
        answer.refusal,
        [hit.chunk_id for hit in result.retrieved],
        result.timings_ms,
        answer.tokens_in,
        answer.tokens_out,
        result.cost,
    )
    return AskResponse(
        answer=answer.text,
        refusal=answer.refusal,
        sources=[
            SourceRef(
                number=number,
                chunk_id=hit.chunk_id,
                document_code=hit.document_code,
                article_numbers=hit.article_numbers,
            )
            for number, hit in enumerate(result.sources, 1)
        ],
        retrieved=[
            RetrievedRef(
                chunk_id=hit.chunk_id,
                document_code=hit.document_code,
                article_numbers=hit.article_numbers,
                score=hit.score,
                char_count=len(hit.text),
            )
            for hit in result.retrieved
        ],
        timings_ms=result.timings_ms,
        tokens_in=answer.tokens_in,
        tokens_out=answer.tokens_out,
        cost=result.cost,
    )
