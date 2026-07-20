from src.validation.validate_company_map import validate


def test_company_map_is_valid() -> None:
    assert validate() == []

