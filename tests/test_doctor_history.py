from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest
from alembic import command
from alembic.config import Config
from app.db.models import Prediction, User
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text

from test_api import client as client
from test_api import register_and_login
from test_api import settings as settings


def seed_history(client: TestClient) -> tuple[dict[str, str], list[int]]:
    headers = register_and_login(client)
    register_and_login(client, "another")
    app = cast(FastAPI, client.app)
    with app.state.session_factory.begin() as db:
        owner = db.scalar(select(User).where(User.username == "student"))
        other = db.scalar(select(User).where(User.username == "another"))
        assert owner is not None and other is not None
        data = [
            (owner, "Anxiety", "v1", datetime(2026, 1, 1, 23, 59, 59, 999999, tzinfo=UTC)),
            (owner, "Anxiety", "v1", datetime(2026, 1, 2, tzinfo=UTC)),
            (owner, "Normal", "v2", datetime(2026, 1, 2, 12, tzinfo=UTC)),
            (owner, "Anxiety", "v1", datetime(2026, 1, 2, 23, 59, 59, 999999, tzinfo=UTC)),
            (owner, "Anxiety", "v1", datetime(2026, 1, 3, tzinfo=UTC)),
            (other, "Anxiety", "v1", datetime(2026, 1, 2, tzinfo=UTC)),
        ]
        rows = [Prediction(user_id=user.id, label=label, confidence=.7, latency_ms=1,
                           model_version=version, created_at=timestamp)
                for user, label, version, timestamp in data]
        db.add_all(rows)
        db.flush()
        ids = [row.id for row in rows]
    return headers, ids


@pytest.mark.parametrize(("params", "indices", "total"), [
    ({"date_from": "2026-01-02"}, [4, 3, 2, 1], 4),
    ({"date_to": "2026-01-02"}, [3, 2, 1, 0], 4),
    ({"date_from": "2026-01-02", "date_to": "2026-01-02"}, [3, 2, 1], 3),
    ({"date_from": "2026-01-02", "date_to": "2026-01-02", "label": "Anxiety",
      "model_version": "v1", "limit": "1", "offset": "1"}, [1], 2),
    ({"date_from": "2026-01-02", "model_version": "v2"}, [2], 1),
    ({"date_from": "2026-01-04"}, [], 0),
    ({"date_to": "9999-12-31"}, [4, 3, 2, 1, 0], 5),
])
def test_date_filters(client: TestClient, params: dict[str, str], indices: list[int], total: int) -> None:
    headers, ids = seed_history(client)
    response = client.get("/history", headers=headers, params=params)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == total
    assert [row["id"] for row in body["items"]] == [ids[index] for index in indices]
    assert body["limit"] == int(params.get("limit", 20))
    assert body["offset"] == int(params.get("offset", 0))


@pytest.mark.parametrize("params", [
    {"date_from": "2026-01-03", "date_to": "2026-01-02"},
    {"date_from": "2026-02-30"}, {"date_to": "invalid"},
])
def test_invalid_dates(client: TestClient, params: dict[str, str]) -> None:
    headers = register_and_login(client)
    assert client.get("/history", headers=headers, params=params).status_code == 422


def test_dates_require_authentication(client: TestClient) -> None:
    assert client.get("/history?date_from=2026-01-01&date_to=2026-01-31").status_code == 401


def test_scores_persist_without_changing_list_or_owner_access(client: TestClient) -> None:
    owner = register_and_login(client)
    other = register_and_login(client, "other")
    prediction = client.post("/forward", headers=owner, json={"text": "A normal day."}).json()
    record_id = prediction["id"]
    detail = client.get(f"/history/{record_id}", headers=owner)
    assert detail.status_code == 200
    assert detail.json()["scores"] == prediction["scores"]
    assert detail.json()["text"] == "A normal day."
    listed = client.get("/history", headers=owner).json()["items"][0]
    assert "scores" not in listed
    assert client.get(f"/history/{record_id}", headers=other).status_code == 404
    assert client.get(f"/history/{record_id}").status_code == 401
    assert client.delete("/history", headers=owner).json()["deleted"] == 1
    assert client.get(f"/history/{record_id}", headers=owner).status_code == 404


def test_legacy_record_still_readable(client: TestClient) -> None:
    headers, ids = seed_history(client)
    record = client.get(f"/history/{ids[0]}", headers=headers)
    assert record.status_code == 200
    assert record.json()["scores"] is None
    assert record.json()["text"] is None
    assert record.json()["doctor_decision"] is None


def test_upgrade_preserves_existing_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"sqlite:///{tmp_path / 'old.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET", "test-migration-secret-at-least-32-characters")
    config = Config("alembic.ini")
    command.upgrade(config, "0001")
    engine = create_engine(url)
    try:
        with engine.begin() as db:
            db.execute(text("INSERT INTO users (id, username, password_hash) VALUES (1, 'legacy', 'hash')"))
            db.execute(text("INSERT INTO predictions (id,user_id,label,confidence,latency_ms,model_version,created_at) "
                            "VALUES (1,1,'Normal',0.8,12,'old','2026-01-01 00:00:00')"))
        command.upgrade(config, "head")
        with engine.connect() as db:
            row = db.execute(text("SELECT label, confidence, scores, text, doctor_decision FROM predictions WHERE id=1")).one()
            assert tuple(row) == ("Normal", .8, None, None, None)
        command.check(config)
        command.downgrade(config, "0001")
        assert not {"scores", "text", "doctor_decision"} & {
            column["name"] for column in inspect(engine).get_columns("predictions")
        }
        command.upgrade(config, "head")
        with engine.connect() as db:
            assert db.execute(text("SELECT count(*) FROM predictions")).scalar() == 1
    finally:
        engine.dispose()


def test_review_is_limited_to_owner_and_can_be_cleared(client: TestClient) -> None:
    owner = register_and_login(client)
    other = register_and_login(client, "another")
    prediction = client.post("/forward", headers=owner, json={"text": "A fictional inquiry."}).json()
    path = f"/history/{prediction['id']}/review"
    review = {"decision": "Follow-up appointment"}
    assert client.put(path, json=review).status_code == 401
    assert client.put(path, headers=other, json=review).status_code == 404
    assert client.put(path, headers=owner, json={"decision": "x" * 4001}).status_code == 422
    assert client.put(path, headers=owner, json={}).status_code == 422
    response = client.put(path, headers=owner, json=review)
    assert response.status_code == 200
    assert response.json()["doctor_decision"] == review["decision"]
    assert response.json()["has_decision"] is True
    listed = client.get("/history", headers=owner).json()["items"][0]
    assert listed["has_decision"] is True
    assert "doctor_decision" not in listed
    assert listed["text_preview"] == "A fictional inquiry."
    assert client.put(path, headers=owner, json={"decision": "Updated"}).json()["doctor_decision"] == "Updated"
    cleared = client.put(path, headers=owner, json={"decision": "   "})
    assert cleared.json()["doctor_decision"] is None
    assert cleared.json()["has_decision"] is False
    assert client.put("/history/999999/review", headers=owner, json=review).status_code == 404


def test_preview_and_source_text(client: TestClient) -> None:
    headers = register_and_login(client)
    source = "  This is a fictional example. " * 20
    response = client.post("/forward", headers=headers, json={"text": source})
    record_id = response.json()["id"]
    detail = client.get(f"/history/{record_id}", headers=headers).json()
    assert detail["text"] == source.strip()
    preview = client.get("/history", headers=headers).json()["items"][0]["text_preview"]
    normalized = " ".join(source.split())
    assert preview == normalized[:160] + "…"
