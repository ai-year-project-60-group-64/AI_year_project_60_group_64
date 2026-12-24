from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from app.core.config import Settings
from app.core.security import issue_token
from app.db.models import User
from app.db.session import make_engine
from app.main import create_app
from app.services.history import save_prediction
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    url = f"sqlite:///{tmp_path / 'history.db'}"
    secret = "x" * 32
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET", secret)
    command.upgrade(Config("alembic.ini"), "head")
    engine = make_engine(url)
    try:
        with Session(engine) as db:
            db.add_all([
                User(id=1, username="alice", password_hash="unused"),
                User(id=2, username="bob", password_hash="unused"),
            ])
            db.flush()
            save_prediction(db, 1, "Stress", 0.8, 10.0, "v1")
            save_prediction(db, 1, "Stress", 0.9, 20.0, "v1")
            save_prediction(db, 1, "Normal", 0.9, 30.0, "v2")
            save_prediction(db, 2, "Stress", 0.9, 900.0, "v1")
    finally:
        engine.dispose()
    return Settings(database_url=url, jwt_secret=SecretStr(secret), model_dir=tmp_path / "absent")


def test_history_version_filter(settings: Settings) -> None:
    headers = {"Authorization": f"Bearer {issue_token(1, settings)}"}
    with TestClient(create_app(settings), headers=headers) as client:
        assert client.get("/history").json()["total"] == 3
        assert client.get("/history?model_version=").status_code == 422
        assert client.get("/history?model_version=missing").json()["total"] == 0
        assert client.get("/history?model_version=v2&label=Stress").json()["total"] == 0
        path = "/history?label=Stress&model_version=v1&limit=1"
        first = client.get(path).json()
        second = client.get(path + "&offset=1").json()
        assert first["total"] == second["total"] == 2
        assert len(first["items"]) == len(second["items"]) == 1
        assert first["items"][0]["latency_ms"] == 20.0
        assert second["items"][0]["latency_ms"] == 10.0


def test_percentiles_by_owner(settings: Settings) -> None:
    headers = {"Authorization": f"Bearer {issue_token(1, settings)}"}
    with TestClient(create_app(settings), headers=headers) as client:
        assert client.get("/stats").json() == {
            "total_predictions": 3,
            "mean_ms": 20.0,
            "p50_ms": 20.0,
            "p95_ms": 29.0,
            "p99_ms": 29.8,
        }
