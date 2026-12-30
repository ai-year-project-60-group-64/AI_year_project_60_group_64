from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Label = Literal[
    "Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"
]
LABELS: tuple[Label, ...] = (
    "Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"
)


class RegisterRequest(BaseModel):
    username: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")]
    password: Annotated[str, StringConstraints(min_length=8, max_length=128)]


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class PredictRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=20000)]


class ClassScore(BaseModel):
    label: Label
    score: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    id: int
    prediction: Label
    confidence: float = Field(ge=0, le=1)
    scores: list[ClassScore]
    inference_time_ms: float = Field(ge=0)
    model_version: str


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    label: Label
    confidence: float
    latency_ms: float
    model_version: str
    created_at: datetime
    text_preview: str | None = None
    has_decision: bool = False


class HistoryDetail(HistoryItem):
    """Prediction metadata with optional source text, model scores and account review."""

    scores: list[ClassScore] | None = None
    text: str | None = None
    doctor_decision: str | None = None


class DoctorReviewRequest(BaseModel):
    """Validated account review text; an empty decision clears the saved review."""

    decision: Annotated[str, StringConstraints(strip_whitespace=True, max_length=4000)]


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


class DeleteResponse(BaseModel):
    deleted: int


class StatsResponse(BaseModel):
    total_predictions: int
    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None


class ModelInfo(BaseModel):
    name: str = "bert-base-uncased"
    version: str
    labels: list[Label] = Field(default_factory=lambda: list(LABELS))
    language: str = "en"
    max_length: int
    ready: bool


class InfoResponse(BaseModel):
    name: str
    description: str
    model: ModelInfo
    limitation: str


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["ok", "unavailable"]
    model: Literal["ok", "unavailable"]


class ErrorResponse(BaseModel):
    detail: str
