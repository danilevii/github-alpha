from src.ingestion.sec import point_in_time_quarters


def test_frames_exclude_ytd_and_later_restatements() -> None:
    facts = [
        {"frame": "CY2024Q1", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-04-20",
         "accepted": "2024-04-20T16:01:00Z", "val": 10, "accn": "first", "form": "10-Q"},
        {"frame": "CY2024Q1", "start": "2024-01-01", "end": "2024-03-31", "filed": "2025-04-20",
         "accepted": "2025-04-20T16:01:00Z", "val": 12, "accn": "restated", "form": "10-K"},
        {"frame": None, "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-07-20",
         "accepted": "2024-07-20T16:01:00Z", "val": 30, "accn": "ytd", "form": "10-Q"},
        {"frame": "CY2024Q4", "start": "2024-10-01", "end": "2024-12-31", "filed": "2025-02-20",
         "accepted": "2025-02-20T16:01:00Z", "val": 14, "accn": "q4", "form": "10-K"},
    ]
    result = point_in_time_quarters("TEST", "0000000001", "Revenues", facts)
    assert result.value.tolist() == [10, 14]
    assert result.fiscal_quarter.tolist() == [1, 4]
    assert result.accession_number.tolist() == ["first", "q4"]
