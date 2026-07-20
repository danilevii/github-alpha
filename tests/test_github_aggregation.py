import pandas as pd

from src.ingestion.github import aggregate_weekly, filter_ownership


def test_weekly_totals_and_ownership() -> None:
    events = pd.DataFrame([
        {"event_id": "1", "repository": "a/b", "occurred_at": "2024-01-02", "kind": "commit"},
        {"event_id": "2", "repository": "a/b", "occurred_at": "2024-01-03", "kind": "commit"},
    ])
    weekly = aggregate_weekly(events)
    assert weekly.commit.sum() == 2
    assert len(filter_ownership(weekly, "2024-01-01", "2024-01-31")) == 1

