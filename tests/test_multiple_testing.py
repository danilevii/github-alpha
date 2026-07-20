from src.phase3 import benjamini_hochberg


def test_bh_adjustment_is_bounded_and_monotone_by_rank() -> None:
    raw = [.04, .001, .2, .03]
    adjusted = benjamini_hochberg(raw)
    assert all(0 <= value <= 1 for value in adjusted)
    ordered = sorted(zip(raw, adjusted, strict=True))
    assert [value for _, value in ordered] == sorted(value for _, value in ordered)
