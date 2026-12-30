from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_user_id_id", "user_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    label: Mapped[str] = mapped_column(String(40))
    confidence: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    text: Mapped[str | None] = mapped_column(Text, nullable=True)
    doctor_decision: Mapped[str | None] = mapped_column(Text, nullable=True)
    scores: Mapped[list[dict[str, str | float]] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )

    @property
    def text_preview(self) -> str | None:
        """Build a compact preview of the saved source text. No arguments are required.

        Returns:
            str | None: Whitespace-normalized first 160 characters, with an ellipsis if truncated; None if no text is saved.
        """
        if self.text is None:
            return None
        preview = " ".join(self.text.split())
        return preview[:160] + ("…" if len(preview) > 160 else "")

    @property
    def has_decision(self) -> bool:
        """Check whether this record contains a non-empty account review. No arguments are required.

        Returns:
            bool: True when the saved review contains non-whitespace characters.
        """
        return bool(self.doctor_decision and self.doctor_decision.strip())
