import pandas as pd
import pytest

from src.targets import event_window


def test_calendar_boundary_fails_loudly() -> None:
    with pytest.raises(ValueError):
        event_window(pd.Timestamp("2025-01-01"), pd.bdate_range("2024-01-01", "2024-01-31"), 1, 1)

