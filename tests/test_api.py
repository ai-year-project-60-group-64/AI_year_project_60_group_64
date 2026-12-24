from collections.abc import Iterator
from pathlib import Path

import jwt
import pytest
from alembic import command
from alembic.config import Config
from app.core.config import Settings
from app.main import create_app
from app.schemas import LABELS, ClassScore
from fastapi.testclient import TestClient
from pydantic import SecretStr

SECRET = "test-secret-not-for-deployment-1234567890"


class FakeClassifier:
    max_length = 256

    def predict(self, text: str) -> list[ClassScore]:
        return [ClassScore(label=label, score=0.7 if label == "Anxiety" else 0.05) for label in LABELS]


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET", SECRET)
    command.upgrade(Config("alembic.ini"), "head")
    return Settings(database_url=url, jwt_secret=SecretStr(SECRET), model_dir=tmp_path / "absent")


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings, FakeClassifier())) as test_client:
        yield test_client


def register_and_login(client: TestClient, username: str = "student") -> dict[str, str]:
    registration = client.post("/auth/register", json={"username": username, "password": "passphrase123"})
    assert registration.status_code == 201
    assert "password_hash" not in registration.json()
    login = client.post("/auth/token", data={"username": username, "password": "passphrase123"})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_info_and_health(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert len(response.json()["model"]["labels"]) == 7
    assert client.get("/health").json() == {"status": "ready", "database": "ok", "model": "ok"}
    assert client.get("/docs").status_code == 200
    assert "OAuth2PasswordBearer" in client.get("/openapi.json").json()["components"]["securitySchemes"]


def test_validation(client: TestClient) -> None:
    headers = register_and_login(client)
    assert client.post("/forward", headers=headers, json={"text": "   "}).status_code == 422
    assert client.post("/forward", headers=headers, json={}).status_code == 422
    assert client.get("/history?limit=0", headers=headers).status_code == 422


def test_jwt_protection(client: TestClient) -> None:
    assert client.delete("/history").status_code == 401
    assert client.get("/history").status_code == 401
    assert client.get("/stats", headers={"Authorization": "Bearer invalid"}).status_code == 401
    token = jwt.encode({"sub": "1", "exp": 1, "iat": 0}, SECRET, algorithm="HS256")
    assert client.delete("/history", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert client.post("/auth/token", data={"username": "missing", "password": "wrong"}).status_code == 401


def test_forward_history_stats_delete(client: TestClient) -> None:
    headers = register_and_login(client)
    initial = client.get("/stats", headers=headers).json()
    assert initial["total_predictions"] == 0 and initial["p95_ms"] is None
    response = client.post("/forward", headers=headers, json={"text": "I worry about tomorrow."})
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["prediction"] == "Anxiety"
    assert len(prediction["scores"]) == 7
    history = client.get("/history?label=Anxiety&limit=1", headers=headers).json()
    assert history["total"] == 1 and history["items"][0]["id"] == prediction["id"]
    assert "text" not in history["items"][0]
    assert history["items"][0]["latency_ms"] + 0.001 >= prediction["inference_time_ms"]
    assert client.get("/history?label=Normal", headers=headers).json()["total"] == 0
    stats = client.get("/stats", headers=headers).json()
    assert stats["total_predictions"] == 1
    assert stats["p50_ms"] == stats["p95_ms"] == stats["p99_ms"]
    assert client.delete("/history", headers=headers).json() == {"deleted": 1}
    assert client.get(f"/history/{prediction['id']}", headers=headers).status_code == 404


def test_isolation_and_duplicate_user(client: TestClient) -> None:
    first = register_and_login(client, "first")
    second = register_and_login(client, "second")
    assert client.post("/auth/register", json={"username": "first", "password": "passphrase123"}).status_code == 400
    row = client.post("/forward", headers=first, json={"text": "A normal day."}).json()
    assert client.get(f"/history/{row['id']}", headers=second).status_code == 404
    assert client.get("/history", headers=second).json()["total"] == 0
    assert client.delete("/history", headers=second).json() == {"deleted": 0}
    assert client.get("/history", headers=first).json()["total"] == 1


def test_model_missing(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/info").status_code == 200
        assert client.get("/health").status_code == 503
        headers = register_and_login(client)
        assert client.post("/forward", headers=headers, json={"text": "Hello"}).status_code == 503
        assert client.get("/stats", headers=headers).json()["total_predictions"] == 0


def test_me_returns_only_current_identity(client: TestClient) -> None:
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer invalid"}).status_code == 401

    first = register_and_login(client, "alice")
    second = register_and_login(client, "bob")
    alice = client.get("/auth/me", headers=first)
    bob = client.get("/auth/me", headers=second)
    assert alice.status_code == bob.status_code == 200
    assert set(alice.json()) == set(bob.json()) == {"id", "username"}
    assert alice.json()["username"] == "alice"
    assert bob.json()["username"] == "bob"
    assert alice.json()["id"] != bob.json()["id"]


def test_forward_requires_valid_token(client: TestClient) -> None:
    headers = register_and_login(client)
    body = {"text": "I worry about tomorrow."}
    assert client.post("/forward", json=body).status_code == 401
    invalid = {"Authorization": "Bearer invalid"}
    assert client.post("/forward", headers=invalid, json=body).status_code == 401
    assert client.get("/history", headers=headers).json()["total"] == 0
    assert client.get("/stats", headers=headers).json()["total_predictions"] == 0
