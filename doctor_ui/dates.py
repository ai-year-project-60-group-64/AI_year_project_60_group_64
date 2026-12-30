"""Read-only Russian dates selected directly from a month calendar."""

import calendar
from datetime import date

import streamlit as st

MONTHS = (
    "Январь", "Февраль", "Март", "Апрель", "Май", "Июнь",
    "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь",
)
WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


def format_date(value: date | None) -> str:
    """Format a selected date for the Russian read-only field.

    Args:
        value: Selected calendar date, or None when no filter is set.

    Returns:
        str: DD.MM.YYYY date or the Russian empty-selection label.
    """
    return f"{value.day:02d}.{value.month:02d}.{value.year:04d}" if value else "Не выбрана"


def move_month(year: int, month: int, delta: int) -> tuple[int, int]:
    """Move a calendar cursor while keeping it within supported date years.

    Args:
        year: Current year between 1 and 9999.
        month: Current month between 1 and 12.
        delta: Number of months to move; negative values move backwards.

    Returns:
        tuple[int, int]: Resulting year and month, clamped to years 1 through 9999.
    """
    index = (year - 1) * 12 + month - 1 + delta
    index = min(max(index, 0), 9999 * 12 - 1)
    return index // 12 + 1, index % 12 + 1


def navigate(key: str, delta: int) -> None:
    """Update the displayed calendar month in Streamlit session state.

    Args:
        key: Unique prefix for this date filter state.
        delta: Number of months to move the calendar cursor.

    Returns:
        None. The stored calendar cursor is updated.
    """
    year, month = st.session_state[key + "_month"]
    st.session_state[key + "_month"] = move_month(year, month, delta)


def choose_date(key: str, value: date | None) -> None:
    """Store a selected date or clear it in Streamlit session state.

    Args:
        key: Unique prefix for this date filter state.
        value: Date to select, or None to reset the filter.

    Returns:
        None. Selection and, when applicable, the month cursor are updated.
    """
    st.session_state[key + "_selected"] = value
    if value is not None:
        st.session_state[key + "_month"] = (value.year, value.month)


def month_calendar(key: str, selected: date | None) -> None:
    """Render a Russian month grid with navigation and reset controls.

    Args:
        key: Unique prefix for widget identifiers and calendar state.
        selected: Currently selected date, or None when the filter is unset.

    Returns:
        None. Calendar controls are rendered in the active Streamlit container.
    """
    current = selected or date.today()
    if key + "_month" not in st.session_state:
        st.session_state[key + "_month"] = (current.year, current.month)
    year, month = st.session_state[key + "_month"]
    previous, title, following = st.columns([1, 5, 1], vertical_alignment="center")
    with previous:
        st.button("‹", key=key + "_previous_month", help="Предыдущий месяц", type="tertiary",
                  disabled=(year, month) == (1, 1), on_click=navigate, args=(key, -1))
    with title:
        st.markdown(f"<div class='calendar-title'>{MONTHS[month - 1]} {year}</div>", unsafe_allow_html=True)
    with following:
        st.button("›", key=key + "_next_month", help="Следующий месяц", type="tertiary",
                  disabled=(year, month) == (9999, 12), on_click=navigate, args=(key, 1))
    first_weekday, last_day = calendar.monthrange(year, month)
    previous_year, previous_month = move_month(year, month, -1)
    previous_last = calendar.monthrange(previous_year, previous_month)[1]
    with st.container(key=key + "_calendar_grid"):
        for col, weekday in zip(st.columns(7, gap="small"), WEEKDAYS, strict=True):
            col.caption(weekday)
        for week_index, week in enumerate(calendar.Calendar(firstweekday=calendar.MONDAY).monthdayscalendar(year, month)):
            for day_index, (col, day) in enumerate(zip(st.columns(7, gap="small"), week, strict=True)):
                with col:
                    position = week_index * 7 + day_index - first_weekday + 1
                    if not day:
                        outside = previous_last + position if position <= 0 else position - last_day
                        st.button(str(outside), key=f"{key}_outside_{year}_{month}_{position}",
                                  disabled=True, type="tertiary", width="stretch")
                        continue
                    value = date(year, month, day)
                    st.button(str(day), key=f"{key}_day_{value.isoformat()}",
                              type="primary" if value == selected else "tertiary", width="stretch",
                              on_click=choose_date, args=(key, value))
    st.divider()
    st.button("Сбросить", key=key + "_reset", type="tertiary", width="stretch",
              on_click=choose_date, args=(key, None))


def date_field(label: str, key: str, value: date | None) -> tuple[date | None, bool]:
    """Render a read-only date value and its adjacent calendar button.

    Args:
        label: Visible Russian label for the date filter.
        key: Unique prefix for widget identifiers and session state.
        value: Previously saved filter value to use before a new selection.

    Returns:
        tuple[date | None, bool]: Selected date and True; calendar selection only produces valid dates.
    """
    selected: date | None = st.session_state.get(key + "_selected", value)
    field, calendar_button = st.columns([3, 1], vertical_alignment="bottom")
    with field:
        st.text_input(label, value=format_date(selected), disabled=True,
                      key=f"{key}_display_{selected}")
    with calendar_button:
        with st.popover(f"Календарь {label}: {format_date(selected)}", icon=":material/calendar_month:",
                        help=f"{label}: выбрать в календаре"):
            month_calendar(key, selected)
    return selected, True
