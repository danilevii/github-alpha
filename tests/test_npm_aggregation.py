import pandas as pd

from src.ingestion.npm import complete_daily_downloads


def test_missing_dates_remain_explicit() -> None:
    result = complete_daily_downloads(pd.DataFrame({"date": ["2024-01-01", "2024-01-03"], "downloads": [1, 3]}), "2024-01-01", "2024-01-03")
    assert len(result) == 3
    assert pd.isna(result.loc[1, "downloads"])

