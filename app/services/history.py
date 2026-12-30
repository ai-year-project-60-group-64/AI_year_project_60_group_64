from datetime import UTC, date, datetime, time
from statistics import mean, quantiles

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import Prediction
from app.schemas import (
    ClassScore,
    DoctorReviewRequest,
    HistoryItem,
    HistoryResponse,
    Label,
    StatsResponse,
)


def save_prediction(db: Session, user_id: int, label: Label, confidence: float,
                    latency_ms: float, model_version: str,
                    scores: list[ClassScore] | None = None, text: str | None = None) -> Prediction:
    """Commit a prediction and its optional source text and model scores.

    Args:
        db: SQLAlchemy session used for persistence.
        user_id: Identifier of the account owning the prediction.
        label: Selected model category.
        confidence: Model score for the selected category.
        latency_ms: Initial processing duration in milliseconds.
        model_version: Version of the model that produced the result.
        scores: Optional validated scores for the model categories.
        text: Optional source text submitted for classification.

    Returns:
        Prediction: Committed and refreshed ORM record.
    """
    record = Prediction(user_id=user_id, label=label, confidence=confidence,
                        latency_ms=latency_ms, model_version=model_version,
                        scores=[score.model_dump() for score in scores] if scores is not None else None, text=text)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_history(
    db: Session,
    user_id: int,
    limit: int,
    offset: int,
    label: Label | None = None,
    model_version: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> HistoryResponse:
    """Fetch one account predictions with filtering applied before counting and pagination.

    Args:
        db: SQLAlchemy session used for queries.
        user_id: Owner whose records may be returned.
        limit: Maximum number of records to return.
        offset: Number of matching records to skip.
        label: Optional exact category filter.
        model_version: Optional exact model version filter.
        date_from: Optional first included day in UTC.
        date_to: Optional last included day in UTC.

    Returns:
        HistoryResponse: Records ordered by descending identifier, matching total and pagination values.
    """
    query = select(Prediction).where(Prediction.user_id == user_id)
    if label is not None:
        query = query.where(Prediction.label == label)
    if model_version is not None:
        query = query.where(Prediction.model_version == model_version)
    if date_from is not None:
        query = query.where(Prediction.created_at >= datetime.combine(date_from, time.min, tzinfo=UTC))
    if date_to is not None:
        query = query.where(Prediction.created_at <= datetime.combine(date_to, time.max, tzinfo=UTC))
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    items = db.scalars(query.order_by(Prediction.id.desc()).offset(offset).limit(limit)).all()
    return HistoryResponse(items=[HistoryItem.model_validate(item) for item in items],
                           total=total, limit=limit, offset=offset)


def delete_history(db: Session, user_id: int) -> int:
    """Commit deletion of every prediction owned by one account.

    Args:
        db: SQLAlchemy session used for deletion.
        user_id: Identifier of the account whose history is deleted.

    Returns:
        int: Number of deleted predictions.
    """
    deleted = db.scalars(delete(Prediction).where(Prediction.user_id == user_id).returning(Prediction.id)).all()
    db.commit()
    return len(deleted)


def get_stats(db: Session, user_id: int) -> StatsResponse:
    """Calculate statistics from one account stored prediction latencies.

    Args:
        db: SQLAlchemy session used to read latency values.
        user_id: Identifier of the account whose statistics are requested.

    Returns:
        StatsResponse: Count, mean and inclusive P50/P95/P99 in milliseconds; empty timings are None.
    """
    values = list(db.scalars(select(Prediction.latency_ms).where(Prediction.user_id == user_id)))
    if not values:
        return StatsResponse(total_predictions=0)
    percentiles = quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return StatsResponse(total_predictions=len(values), mean_ms=round(mean(values), 3),
                         p50_ms=round(percentiles[49], 3), p95_ms=round(percentiles[94], 3),
                         p99_ms=round(percentiles[98], 3))


def save_review(db: Session, user_id: int, record_id: int, review: DoctorReviewRequest) -> Prediction | None:
    """Commit a review update only when the prediction belongs to the account.

    Args:
        db: SQLAlchemy session used to retrieve and update the record.
        user_id: Identifier of the account allowed to update the prediction.
        record_id: Identifier of the prediction to update.
        review: Validated review; empty text clears the stored decision.

    Returns:
        Prediction | None: Updated ORM record, or None when the record is unavailable to this account.
    """
    record = db.scalar(select(Prediction).where(Prediction.id == record_id, Prediction.user_id == user_id))
    if record is None:
        return None
    record.doctor_decision = review.decision or None
    db.commit()
    db.refresh(record)
    return record
