from src.features import contributor_concentration


def test_concentration_bounds() -> None:
    assert contributor_concentration([]) is None
    value = contributor_concentration([5, 3, 2])
    assert value is not None and 0 <= value <= 1

