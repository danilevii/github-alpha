import pandas as pd

from src.pipeline import ROOT


def test_panel_unique_key_and_explicit_missingness() -> None:
    panel = pd.read_parquet(ROOT / "data/processed/pilot_panel.parquet")
    assert not panel.duplicated(["ticker", "announcement_timestamp"]).any()
    assert panel.npm_download_growth_90d.isna().any()
    assert panel.is_synthetic.all()

