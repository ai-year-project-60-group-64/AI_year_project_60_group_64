from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.core.security import CurrentUser
from app.db.models import Prediction
from app.db.session import DB
from app.schemas import (
    DeleteResponse,
    ErrorResponse,
    HistoryItem,
    HistoryResponse,
    Label,
    StatsResponse,
)
from app.services.history import delete_history, get_stats, list_history

router = APIRouter(tags=["History"], responses={401: {"model": ErrorResponse}})


@router.get("/history", response_model=HistoryResponse)
def history(
    user: CurrentUser,
    db: DB,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    label: Label | None = None,
    model_version: Annotated[str | None, Query(min_length=1)] = None,
) -> HistoryResponse:
    """List the current user's predictions, optionally filtered by label and model version."""
    return list_history(db, user.id, limit, offset, label, model_version=model_version)


@router.get("/history/{record_id}", response_model=HistoryItem,
            responses={404: {"model": ErrorResponse}})
def history_detail(record_id: int, user: CurrentUser, db: DB) -> Prediction:
    record = db.scalar(select(Prediction).where(Prediction.id == record_id, Prediction.user_id == user.id))
    if record is None:
        raise HTTPException(404, "Prediction not found")
    return record


@router.delete("/history", response_model=DeleteResponse)
def clear_history(user: CurrentUser, db: DB) -> DeleteResponse:
    return DeleteResponse(deleted=delete_history(db, user.id))


@router.get("/stats", response_model=StatsResponse)
def stats(user: CurrentUser, db: DB) -> StatsResponse:
    """Statistics for successful predictions belonging to the current user."""
    return get_stats(db, user.id)
