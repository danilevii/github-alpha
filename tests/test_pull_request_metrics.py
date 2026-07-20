import pandas as pd

from src.features import pull_request_metrics


def test_merge_time_excludes_unmerged_prs() -> None:
    prs = pd.DataFrame({"created_at": ["2024-01-01", "2024-01-01"],
                        "merged_at": ["2024-01-02", None]})
    result = pull_request_metrics(prs)
    assert result == {"merge_rate": .5, "median_merge_hours": 24.0}

