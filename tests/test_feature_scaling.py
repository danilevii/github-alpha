import numpy as np
import pandas as pd

from src.features import TrainOnlyIndexer


def test_scaler_uses_training_distribution() -> None:
    train = pd.DataFrame({"a": [0., 2.], "b": [1., 3.]})
    test = pd.DataFrame({"a": [100.], "b": [100.]})
    indexer = TrainOnlyIndexer(["a", "b"], np.array([1., 1.])).fit(train)
    before = indexer.scaler.mean_.copy()
    indexer.transform(test)
    assert np.array_equal(before, indexer.scaler.mean_)

