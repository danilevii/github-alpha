import pandas as pd

from src.targets import event_window


def test_weekend_announcement_maps_to_next_trading_day() -> None:
    days = pd.bdate_range("2024-01-01", "2024-01-12")
    window = event_window(pd.Timestamp("2024-01-06"), days, 1, 1)
    assert list(window) == list(pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"]))

