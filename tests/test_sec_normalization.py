from src.ingestion.sec import quarterly_from_facts


def test_earliest_discrete_quarter_is_retained() -> None:
    facts = [
        {"fy": 2024, "fp": "Q1", "form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-04-20", "val": 10},
        {"fy": 2024, "fp": "Q1", "form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2025-04-20", "val": 12},
        {"fy": 2024, "fp": "Q2", "form": "10-Q", "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-07-20", "val": 30},
    ]
    result = quarterly_from_facts("TEST", "0000000001", facts)
    assert result.val.tolist() == [10]

