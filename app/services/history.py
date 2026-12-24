from statistics import mean, quantiles

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import Prediction
from app.schemas import HistoryItem, HistoryResponse, Label, StatsResponse


def save_prediction(db: Session, user_id: int, label: Label, confidence: float,
                    latency_ms: float, model_version: str) -> Prediction:
    record = Prediction(user_id=user_id, label=label, confidence=confidence,
                        latency_ms=latency_ms, model_version=model_version)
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
) -> HistoryResponse:
    query = select(Prediction).where(Prediction.user_id == user_id)
    if label is not None:
        query = query.where(Prediction.label == label)
    if model_version is not None:
        query = query.where(Prediction.model_version == model_version)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    items = db.scalars(query.order_by(Prediction.id.desc()).offset(offset).limit(limit)).all()
    return HistoryResponse(items=[HistoryItem.model_validate(item) for item in items],
                           total=total, limit=limit, offset=offset)


def delete_history(db: Session, user_id: int) -> int:
    deleted = db.scalars(delete(Prediction).where(Prediction.user_id == user_id).returning(Prediction.id)).all()
    db.commit()
    return len(deleted)


def get_stats(db: Session, user_id: int) -> StatsResponse:
    values = list(db.scalars(select(Prediction.latency_ms).where(Prediction.user_id == user_id)))
    if not values:
        return StatsResponse(total_predictions=0)
    percentiles = quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return StatsResponse(total_predictions=len(values), mean_ms=round(mean(values), 3),
                         p50_ms=round(percentiles[49], 3), p95_ms=round(percentiles[94], 3),
                         p99_ms=round(percentiles[98], 3))
