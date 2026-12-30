from datetime import date
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.core.security import CurrentUser
from app.db.models import Prediction
from app.db.session import DB
from app.schemas import (
    DeleteResponse,
    DoctorReviewRequest,
    ErrorResponse,
    HistoryDetail,
    HistoryResponse,
    Label,
    StatsResponse,
)
from app.services.history import delete_history, get_stats, list_history, save_review

router = APIRouter(tags=["History"], responses={401: {"model": ErrorResponse}})


@router.get("/history", response_model=HistoryResponse)
def history(
    user: CurrentUser,
    db: DB,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    label: Label | None = None,
    model_version: Annotated[str | None, Query(min_length=1)] = None,
    date_from: Annotated[date | None, Query(description="First day, inclusive (UTC)")] = None,
    date_to: Annotated[date | None, Query(description="Last day, inclusive (UTC)")] = None,
) -> HistoryResponse:
    """Return the current account history with optional category, version and UTC date filters.

    Args:
        user: Authenticated account supplied by the JWT dependency.
        db: Request-scoped SQLAlchemy session.
        limit: Page size, validated between 1 and 100.
        offset: Non-negative number of matching records to skip.
        label: Optional exact prediction category.
        model_version: Optional exact model version.
        date_from: Optional first included creation date in UTC.
        date_to: Optional last included creation date in UTC.

    Returns:
        HistoryResponse: Matching records, total count and pagination values.

    Raises:
        HTTPException: The date range is reversed (422); authentication errors are handled by dependencies.
    """
    if date_from is not None and date_to is not None and date_from > date_to:
        raise HTTPException(422, "date_from must be on or before date_to")
    return list_history(db, user.id, limit, offset, label, model_version=model_version,
                        date_from=date_from, date_to=date_to)


@router.get("/history/{record_id}", response_model=HistoryDetail,
            responses={404: {"model": ErrorResponse}})
def history_detail(record_id: int, user: CurrentUser, db: DB) -> Prediction:
    """Return one prediction belonging to the authenticated account.

    Args:
        record_id: Identifier of the requested prediction.
        user: Authenticated owner supplied by the JWT dependency.
        db: Request-scoped SQLAlchemy session.

    Returns:
        Prediction: ORM record serialized with the HistoryDetail response schema.

    Raises:
        HTTPException: The record is missing or belongs to another account (404).
    """
    record = db.scalar(select(Prediction).where(Prediction.id == record_id, Prediction.user_id == user.id))
    if record is None:
        raise HTTPException(404, "Prediction not found")
    return record


@router.delete("/history", response_model=DeleteResponse)
def clear_history(user: CurrentUser, db: DB) -> DeleteResponse:
    """Delete every stored prediction belonging to the authenticated account.

    Args:
        user: Authenticated owner supplied by the JWT dependency.
        db: Request-scoped SQLAlchemy session.

    Returns:
        DeleteResponse: Number of deleted predictions.
    """
    return DeleteResponse(deleted=delete_history(db, user.id))


@router.get("/stats", response_model=StatsResponse)
def stats(user: CurrentUser, db: DB) -> StatsResponse:
    """Return latency statistics for the authenticated account stored predictions.

    Args:
        user: Authenticated owner supplied by the JWT dependency.
        db: Request-scoped SQLAlchemy session.

    Returns:
        StatsResponse: Prediction count, mean latency and P50/P95/P99, or null timings for empty history.
    """
    return get_stats(db, user.id)


@router.put("/history/{record_id}/review", response_model=HistoryDetail,
            responses={404: {"model": ErrorResponse}})
def update_review(record_id: int, body: DoctorReviewRequest, user: CurrentUser, db: DB) -> Prediction:
    """Save or clear a review on the current account own prediction.

    Args:
        record_id: Identifier of the prediction being reviewed.
        body: Validated review text; blank text clears the review.
        user: Authenticated owner supplied by the JWT dependency.
        db: Request-scoped SQLAlchemy session.

    Returns:
        Prediction: Updated ORM record serialized as HistoryDetail.

    Raises:
        HTTPException: The record is missing or belongs to another account (404).
    """
    record = save_review(db, user.id, record_id, body)
    if record is None:
        raise HTTPException(404, "Prediction not found")
    return record
