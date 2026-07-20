from pathlib import Path

from src.ingestion.base import CachedJsonClient


def test_pagination_and_deduplication(tmp_path: Path) -> None:
    def transport(_url: str, params: dict) -> list[dict]:
        if params["page"] == 1:
            return [{"id": i} for i in range(100)]
        return [{"id": 99}, {"id": 100}]
    result = CachedJsonClient(tmp_path, transport).paginate("github")
    assert len(result) == 101

