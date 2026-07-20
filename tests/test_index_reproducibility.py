import pandas as pd

from src.phase2 import FAMILIES, generate_research_panel


def test_equal_weight_indices_reproduce() -> None:
    first = generate_research_panel()
    second = generate_research_panel()
    columns = [f"{family}_equal_weight" for family in FAMILIES]
    pd.testing.assert_frame_equal(first[columns], second[columns])

