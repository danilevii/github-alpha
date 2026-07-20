from pathlib import Path

import pytest

from src.ingestion.market import load_adjusted_prices


def test_adjusted_market_schema_and_uniqueness(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text("ticker,date,adjusted_close,source,retrieved_at\nNET,2024-01-02,80.1,vendor,2024-02-01T00:00:00Z\n",
                    encoding="utf-8")
    assert len(load_adjusted_prices(path)) == 1
    path.write_text("ticker,date,adjusted_close,source,retrieved_at\nNET,2024-01-02,80,vendor,2024-02-01T00:00:00Z\nNET,2024-01-02,81,vendor,2024-02-01T00:00:00Z\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_adjusted_prices(path)

