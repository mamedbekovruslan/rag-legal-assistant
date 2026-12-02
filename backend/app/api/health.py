from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db import get_engine, ping

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db: Literal["ok", "unavailable"]


async def db_is_alive(engine: Annotated[AsyncEngine, Depends(get_engine)]) -> bool:
    return await ping(engine)


@router.get("/health")
async def health(
    response: Response, db_alive: Annotated[bool, Depends(db_is_alive)]
) -> HealthResponse:
    if not db_alive:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="degraded", db="unavailable")
    return HealthResponse(status="ok", db="ok")
