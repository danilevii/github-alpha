import pandas as pd

from src.pipeline import ROOT


def test_all_features_precede_announcement() -> None:
    panel = pd.read_parquet(ROOT / "data/processed/pilot_panel.parquet")
    assert (panel.feature_window_end < panel.announcement_timestamp).all()

