import pandas as pd

from src.targets import abnormal_return


def test_benchmark_is_subtracted_and_missing_is_not_zero() -> None:
    index = pd.date_range("2024-01-01", periods=3)
    assert abnormal_return(pd.Series([.01, .02, .03], index=index), pd.Series([.005] * 3, index=index)) == .045
    assert abnormal_return(pd.Series([.01, None], index=index[:2]), pd.Series([0., 0.], index=index[:2])) is None

