import pandas as pd

from src.features import issue_metrics


def test_missing_issue_data_is_not_zero() -> None:
    result = issue_metrics(pd.DataFrame(columns=["created_at", "closed_at"]), pd.Timestamp("2024-02-01", tz="UTC"))
    assert result["backlog"] is None
    assert result["median_age_days"] is None

