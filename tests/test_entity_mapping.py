from src.pipeline import companies


def test_repositories_are_unique_and_dated() -> None:
    repositories = [repo for company in companies() for repo in company["repositories"]]
    assert len({repo["name"].lower() for repo in repositories}) == len(repositories)
    assert all(repo["ownership_start"] for repo in repositories)

