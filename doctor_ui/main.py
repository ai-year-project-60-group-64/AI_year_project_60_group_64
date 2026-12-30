import os
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import cast

import streamlit as st
from app.schemas import LABELS, Label
from pydantic import ValidationError

from doctor_ui.api import ApiClient, ApiError
from doctor_ui.dates import date_field
from doctor_ui.state import Filters

PAGE_SIZE = 10
LABEL_NAMES = {
    "Anxiety": "Тревога",
    "Bipolar": "Биполярная тематика",
    "Depression": "Депрессивная тематика",
    "Normal": "Нейтральная тематика",
    "Personality disorder": "Расстройства личности",
    "Stress": "Стресс",
    "Suicidal": "Суицидальная тематика",
}


def format_time(value: datetime) -> str:
    """Format a prediction timestamp as a Russian date and UTC time.

    Args:
        value: Timestamp to display; a naive timestamp is treated as UTC.

    Returns:
        str: Timestamp formatted as DD.MM.YYYY HH:MM UTC.
    """
    utc = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return utc.strftime("%d.%m.%Y %H:%M UTC")


def clear_login() -> None:
    """Clear the current Streamlit session and select the login screen. No arguments are required.

    Returns:
        None. Authentication, navigation and filter state are cleared.
    """
    for key in list(st.session_state):
        del st.session_state[key]
    st.session_state.screen = "login"


def login_screen(base_url: str) -> None:
    """Render the login form and store a successful JWT in session state.

    Args:
        base_url: Shared API URL used for credential exchange and account lookup.

    Returns:
        None. The form or an error is displayed; successful login triggers a Streamlit rerun.
    """
    st.title("Вход в кабинет врача")
    st.caption("Используйте учётную запись, созданную в API проекта.")
    if notice := st.session_state.pop("login_notice", None):
        st.info(notice)
    with st.form("login", clear_on_submit=True):
        username = st.text_input("Логин", key="login_username")
        password = st.text_input("Пароль", type="password", key="login_password")
        submitted = st.form_submit_button("Войти", type="primary")
    if submitted:
        if not username.strip() or not password:
            st.error("Введите логин и пароль.")
            return
        try:
            token = ApiClient(base_url).login(username.strip(), password)
            account = ApiClient(base_url, token).me()
        except (ApiError, ValidationError) as exc:
            st.error(str(exc) if isinstance(exc, ApiError) else "API вернул неожиданный формат данных.")
            return
        st.session_state.token = token
        st.session_state.username = account.username
        st.session_state.screen = "history"
        st.rerun()
    if st.button("На главную"):
        st.session_state.screen = "home"
        st.rerun()


def open_record(record_id: int) -> None:
    """Select a prediction and navigate to its detail screen.

    Args:
        record_id: Identifier of the prediction selected from the history list.

    Returns:
        None. The selected identifier and screen are saved in session state.
    """
    st.session_state.selected_id = record_id
    st.session_state.screen = "detail"


def history_screen(api: ApiClient) -> None:
    """Render filtered history with clickable rows and pagination controls.

    Args:
        api: Authenticated client used to retrieve the current account history.

    Returns:
        None. History and controls are rendered; navigation may trigger a rerun.

    Raises:
        ApiError: The history request fails or authorization expires.
        ValidationError: The API returns data that does not match the history schema.
    """
    st.title("Обращения")
    st.caption("История текущего аккаунта. Сначала новые записи, по номеру обращения.")
    previous: Filters = st.session_state.get("filters", Filters())
    col1, col2, col3 = st.columns([1, 1, 1.4])
    with col1:
        start, start_valid = date_field("Дата с", "filter_from", previous.date_from)
    with col2:
        end, end_valid = date_field("Дата по", "filter_to", previous.date_to)
    with col3:
        options = ["Все категории", *LABELS]
        category = st.selectbox("Категория", options, index=options.index(previous.label),
                                format_func=lambda label: LABEL_NAMES.get(label, label), key="filter_label")
    if not start_valid or not end_valid:
        return
    filters = Filters(start, end, category)
    if filters != previous:
        st.session_state.offset = 0
    st.session_state.filters = filters
    if start is not None and end is not None and start > end:
        st.error("Дата начала должна быть не позднее даты окончания.")
        return
    offset: int = st.session_state.get("offset", 0)
    label = cast(Label, category) if category in LABELS else None
    history = api.history(limit=PAGE_SIZE, offset=offset, label=label, date_from=start, date_to=end)
    if offset and offset >= history.total:
        st.session_state.offset = max(0, (history.total - 1) // PAGE_SIZE * PAGE_SIZE)
        st.rerun()
    count, refresh = st.columns([8, 1])
    with count:
        st.write(f"Найдено обращений: {history.total}")
    with refresh:
        st.button("↻", key="refresh", help="Обновить список")
    if not history.items:
        st.info("По выбранным условиям обращений нет." if filters != Filters() else "История пока пуста.")
        return
    with st.container(key="case_list"):
        st.html('<div class="case-header"><span>№</span><span>Дата и время</span>'
                '<span>Категория</span><span>Уверенность</span>'
                '<span>Обращение</span><span>Заключение</span></div>')
        for item in history.items:
            with st.container(key=f"case_row_{item.id}"):
                preview = escape(item.text_preview or "Текст не сохранён")
                st.html(
                    '<div class="case-row">'
                    f'<span class="case-number">{item.id}</span>'
                    f'<span>{format_time(item.created_at)}</span>'
                    f'<span>{escape(LABEL_NAMES[item.label])}</span>'
                    f'<span>{item.confidence:.1%}</span>'
                    f'<span class="case-preview" title="{preview}">{preview}</span>'
                    f'<span>{"Есть" if item.has_decision else "Нет"}</span></div>'
                )
                st.button(f"Открыть обращение № {item.id}", key=f"open_record_{item.id}",
                          on_click=open_record, args=(item.id,), width="stretch")
    st.caption("Нажмите на строку, чтобы открыть подробности.")
    back, page, forward = st.columns([1, 3, 1])
    with back:
        if st.button("Назад", disabled=offset == 0):
            st.session_state.offset = max(0, offset - PAGE_SIZE)
            st.rerun()
    with page:
        st.caption(f"{offset + 1}–{offset + len(history.items)} из {history.total}")
    with forward:
        if st.button("Вперёд", disabled=offset + PAGE_SIZE >= history.total):
            st.session_state.offset = offset + PAGE_SIZE
            st.rerun()


def detail_screen(api: ApiClient) -> None:
    """Render the selected prediction, model scores and editable account review.

    Args:
        api: Authenticated client used to load details and save the review.

    Returns:
        None. Details and a review form are rendered for selected_id in session state.

    Raises:
        ApiError: The record is unavailable, authorization expires or saving fails.
        ValidationError: The review or API response does not match its schema.
    """
    if st.button("← К списку", key="back_to_history"):
        st.session_state.pop("selected_id", None)
        st.session_state.screen = "history"
        st.rerun()
    record = api.detail(st.session_state.selected_id)
    st.title(f"Обращение № {record.id}")
    st.caption(format_time(record.created_at))
    category, confidence = st.columns(2)
    with category.container(key="case_category"):
        st.metric("Категория", LABEL_NAMES[record.label])
    confidence.metric("Уверенность модели", f"{record.confidence:.1%}")
    st.subheader("Текст обращения")
    if record.text is None:
        st.info("Для этой записи исходный текст не сохранён.")
    else:
        st.text(record.text)
    st.subheader("Оценки по категориям")
    if record.scores is None:
        st.info("Для этой записи сохранены только категория и уверенность. Оценки остальных классов отсутствуют.")
    else:
        for score in sorted(record.scores, key=lambda item: item.score, reverse=True):
            st.progress(score.score, text=f"{LABEL_NAMES[score.label]} · {score.score:.1%}")
    st.subheader("Заключение")
    with st.form(f"review_{record.id}"):
        decision = st.text_area("Заключение по обращению", value=record.doctor_decision or "",
                                max_chars=4000, height=140)
        if st.form_submit_button("Сохранить", type="primary"):
            api.save_review(record.id, decision)
            st.success("Заключение сохранено.")
    st.caption("Оценки модели относятся к категориям текста и не являются вероятностью медицинского диагноза.")


def main() -> None:
    """Configure and render the doctor viewer according to session navigation state. No arguments are required.

    Returns:
        None. The landing, login, history or detail screen is displayed.
    """
    st.set_page_config(page_title="Mental Health · Кабинет врача", page_icon="➕", layout="wide",
                        menu_items={"Get help": None, "Report a bug": None, "About": None})
    st.html(Path(__file__).with_name("styles.css"))
    base_url = os.environ.get("DOCTOR_API_URL", "http://localhost:8000")
    screen = st.session_state.get("screen", "home")
    if screen == "home":
        st.title("Mental Health")
        st.write("Просмотр результатов анализа обращений")
        if st.button("Я врач", type="primary", key="doctor_entry"):
            st.session_state.screen = "login"
            st.rerun()
        return
    if not st.session_state.get("token"):
        login_screen(base_url)
        return
    with st.sidebar:
        st.header("Кабинет врача")
        st.write(st.session_state.username)
        if st.button("Выйти", key="logout"):
            clear_login()
            st.rerun()
    try:
        api = ApiClient(base_url, st.session_state.token)
        if screen == "detail":
            detail_screen(api)
        else:
            history_screen(api)
    except ApiError as exc:
        if exc.status == 401:
            clear_login()
            st.session_state.login_notice = str(exc)
            st.rerun()
        st.error(str(exc))
    except ValidationError:
        st.error("Формат ответа API отличается от ожидаемого. Проверьте версию сервера.")


if __name__ == "__main__":
    main()
