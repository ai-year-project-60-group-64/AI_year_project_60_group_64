from datetime import date

import pytest
from doctor_ui.dates import format_date, move_month


@pytest.mark.parametrize(("value", "expected"), [
    (None, "Не выбрана"), (date(2026, 1, 5), "05.01.2026"),
    (date(2024, 2, 29), "29.02.2024"), (date(1, 1, 1), "01.01.0001"),
])
def test_russian_calendar_display(value: date | None, expected: str) -> None:
    assert format_date(value) == expected


@pytest.mark.parametrize(("year", "month", "delta", "expected"), [
    (2026, 12, 1, (2027, 1)), (2026, 1, -1, (2025, 12)),
    (2024, 2, 1, (2024, 3)), (1, 1, -1, (1, 1)),
    (9999, 12, 1, (9999, 12)),
])
def test_month_navigation(year: int, month: int, delta: int, expected: tuple[int, int]) -> None:
    assert move_month(year, month, delta) == expected
