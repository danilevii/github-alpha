import numpy as np
import pandas as pd
import pytest

from src.features import TrainOnlyIndexer


def test_transform_before_fit_fails_loudly() -> None:
    indexer = TrainOnlyIndexer(["a"], np.array([1.]))
    with pytest.raises(RuntimeError):
        indexer.transform(pd.DataFrame({"a": [1.]}))

