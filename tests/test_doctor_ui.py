from datetime import date
from pathlib import Path
from typing import cast

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ENTRY = Path(__file__).resolve().parents[1] / "doctor_ui" / "main.py"


def mock_api(monkeypatch: pytest.MonkeyPatch, *, legacy: bool = False, count: int = 1) -> list[httpx.Request]:
    calls: list[httpx.Request] = []
    item = {"id": 17, "label": "Anxiety", "confidence": .7, "latency_ms": 12,
            "model_version": "test", "created_at": "2026-01-02T00:00:00Z",
            "doctor_decision": None, "has_decision": False}

    def request(method: str, url: str, **kwargs: object) -> httpx.Response:
        req = httpx.Request(method, url, params=kwargs.get("params"))  # type: ignore[arg-type]
        calls.append(req)
        if url.endswith("/auth/token"):
            assert kwargs["data"] == {"username": "doctor", "password": "passphrase123"}
            return httpx.Response(200, json={"access_token": "session-token", "token_type": "bearer"})
        assert kwargs["headers"] == {"Authorization": "Bearer session-token"}
        if url.endswith("/auth/me"):
            return httpx.Response(200, json={"id": 1, "username": "doctor"})
        if url.endswith("/history/17/review"):
            decision = cast(dict[str, str], kwargs["json"])["decision"]
            item["doctor_decision"] = decision or None
            item["has_decision"] = bool(decision)
            return httpx.Response(200, json={**item, "text": "A fictional inquiry.", "scores": None})
        if url.endswith("/history/17"):
            scores = None if legacy else [{"label": "Anxiety", "score": .7}, {"label": "Normal", "score": .3}]
            return httpx.Response(200, json={**item, "scores": scores, "text": None if legacy else "A fictional inquiry."})
        assert url.endswith("/history")
        params = cast(dict[str, str | int], kwargs["params"])
        offset = int(params["offset"])
        rows = [{**item, "id": 17 + i} for i in range(offset, min(offset + 10, count))]
        return httpx.Response(200, json={"items": rows, "total": count, "limit": 10, "offset": offset})

    monkeypatch.setattr(httpx, "request", request)
    return calls


def login(app: AppTest) -> AppTest:
    app.button(key="doctor_entry").click().run()
    app.text_input(key="login_username").set_value("doctor")
    app.text_input(key="login_password").set_value("passphrase123")
    next(button for button in app.button if button.label == "Войти").click().run()
    assert not app.exception
    return app


def test_landing_login_filters_and_logout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    assert not calls
    assert app.title[0].value == "Mental Health"
    login(app)
    assert app.title[0].value == "Обращения"
    app.selectbox(key="filter_label").set_value("Anxiety").run()
    assert calls[-1].url.params["label"] == "Anxiety"
    select_date(app, "filter_from", date(2026, 1, 2))
    assert calls[-1].url.params["date_from"] == "2026-01-02"
    app.session_state["selected_id"] = 17
    app.session_state["screen"] = "detail"
    app.run()
    assert not app.exception
    assert app.title[0].value == "Обращение № 17"
    assert len(app.get("progress")) == 2
    app.button(key="back_to_history").click().run()
    assert not app.exception
    assert app.selectbox(key="filter_label").value == "Anxiety"
    assert calls[-1].url.params["date_from"] == "2026-01-02"
    app.button(key="logout").click().run()
    assert app.title[0].value == "Вход в кабинет врача"
    assert "token" not in app.session_state


def test_legacy_details(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api(monkeypatch, legacy=True)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    app.session_state["selected_id"] = 17
    app.session_state["screen"] = "detail"
    app.run()
    assert not app.exception
    assert any("Оценки остальных классов отсутствуют" in info.value for info in app.info)


def test_bad_password_and_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def unauthorized(*args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(401)

    monkeypatch.setattr(httpx, "request", unauthorized)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    app.button(key="doctor_entry").click().run()
    app.text_input(key="login_username").set_value("doctor")
    app.text_input(key="login_password").set_value("wrong")
    next(button for button in app.button if button.label == "Войти").click().run()
    assert not app.exception
    assert app.error[0].value == "Неверный логин или пароль."

    def offline(*args: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "request", offline)
    app.text_input(key="login_username").set_value("doctor")
    app.text_input(key="login_password").set_value("passphrase123")
    next(button for button in app.button if button.label == "Войти").click().run()
    assert "API недоступен" in app.error[0].value


def test_expired_session_requires_login(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    monkeypatch.setattr(httpx, "request", lambda *a, **k: httpx.Response(401))
    app.button(key="refresh").click().run()
    assert not app.exception
    assert app.title[0].value == "Вход в кабинет врача"
    assert "token" not in app.session_state
    assert "Сессия истекла" in app.info[0].value


def test_review_saved_in_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    app.session_state["selected_id"] = 17
    app.session_state["screen"] = "detail"
    app.run()
    app.text_area[0].set_value("Follow-up appointment")
    next(button for button in app.button if button.label == "Сохранить").click().run()
    assert not app.exception
    assert app.success[0].value == "Заключение сохранено."
    app.button(key="back_to_history").click().run()
    app.session_state["selected_id"] = 17
    app.session_state["screen"] = "detail"
    app.run()
    assert app.text_area[0].value == "Follow-up appointment"


def test_pagination_survives_rerun_and_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = mock_api(monkeypatch, count=11)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    next(button for button in app.button if button.label == "Вперёд").click().run()
    assert not app.exception
    assert app.session_state["offset"] == 10
    assert calls[-1].url.params["offset"] == "10"
    app.button(key="refresh").click().run()
    assert app.session_state["offset"] == 10
    next(button for button in app.button if button.label == "Назад").click().run()
    assert app.session_state["offset"] == 0


def select_date(app: AppTest, key: str, selected: date) -> None:
    app.session_state[key + "_month"] = (selected.year, selected.month)
    app.run()
    app.button(key=f"{key}_day_{selected.isoformat()}").click().run()


def test_readonly_date_selection_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    display = app.text_input(key="filter_from_display_None")
    assert display.disabled
    assert display.value == "Не выбрана"
    assert len(app.date_input) == 0
    select_date(app, "filter_from", date(2026, 1, 5))
    assert not app.exception
    assert app.text_input(key="filter_from_display_2026-01-05").value == "05.01.2026"
    assert calls[-1].url.params["date_from"] == "2026-01-05"
    app.button(key="filter_from_reset").click().run()
    assert "date_from" not in calls[-1].url.params
    assert app.text_input(key="filter_from_display_None").value == "Не выбрана"


def test_calendar_navigation_and_leap_day(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    app.session_state["filter_from_month"] = (2024, 3)
    app.run()
    app.button(key="filter_from_previous_month").click().run()
    assert app.session_state["filter_from_month"] == (2024, 2)
    app.button(key="filter_from_day_2024-02-29").click().run()
    assert not app.exception
    assert app.text_input(key="filter_from_display_2024-02-29").value == "29.02.2024"


def test_selected_range_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    select_date(app, "filter_from", date(2026, 1, 6))
    count = len(calls)
    select_date(app, "filter_to", date(2026, 1, 5))
    assert not app.exception
    assert "Дата начала" in app.error[0].value
    # Opening/navigating the calendar may refresh history; an invalid selected range must not reach the API.
    assert calls[-1].url.params.get("date_to") is None
    assert len(calls) >= count


def test_clickable_row_opens_record_without_selection_checkbox(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api(monkeypatch)
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    login(app)
    assert len(app.dataframe) == 0
    assert len(app.checkbox) == 0
    app.button(key="open_record_17").click().run()
    assert not app.exception
    assert app.title[0].value == "Обращение № 17"
    app.button(key="back_to_history").click().run()
    assert app.title[0].value == "Обращения"
    assert app.button(key="open_record_17")
