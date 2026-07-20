import pandas as pd

from src.ingestion.github import aggregate_weekly


def test_duplicate_events_count_once() -> None:
    data = pd.DataFrame([{"event_id": "1", "repository": "a/b", "occurred_at": "2024-01-02", "kind": "commit"}] * 2)
    assert aggregate_weekly(data).commit.sum() == 1

