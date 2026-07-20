import pandas as pd

from src.pipeline import ROOT


def test_cutoff_and_windows_are_present() -> None:
    panel = pd.read_parquet(ROOT / "data/processed/pilot_panel.parquet")
    assert panel.prediction_cutoff_timestamp.notna().all()
    assert (panel.feature_window_start < panel.feature_window_end).all()

