from src.pipeline import companies


def test_three_or_more_deterministic_package_mappings() -> None:
    packages = [package for company in companies() for package in company["npm_packages"]]
    assert len(packages) >= 3
    assert len(packages) == len(set(packages))

