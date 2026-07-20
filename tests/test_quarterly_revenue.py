import pandas as pd

from src.pipeline import ROOT


def test_processed_revenue_has_lineage_and_unique_keys() -> None:
    data = pd.read_parquet(ROOT / "data/processed/financials.parquet")
    assert data.revenue.notna().mean() >= 0.8
    assert not data.duplicated(["ticker", "fiscal_year", "fiscal_quarter"]).any()
    assert data.source_path.map(lambda p: (ROOT / p).exists()).all()

