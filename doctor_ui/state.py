"""Filter values persist across Streamlit reruns through an imported class."""

from dataclasses import dataclass
from datetime import date


@dataclass
class Filters:
    """Saved history filters that survive Streamlit reruns.

    Attributes:
        date_from: First included UTC day, or None.
        date_to: Last included UTC day, or None.
        label: Selected category or the all-categories display label."""

    date_from: date | None = None
    date_to: date | None = None
    label: str = "Все категории"
