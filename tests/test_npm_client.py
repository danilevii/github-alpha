from pathlib import Path

from src.ingestion.base import CachedJsonClient


def test_npm_raw_response_cache(tmp_path: Path) -> None:
    client = CachedJsonClient(tmp_path, lambda _url, _params: {"downloads": 12})
    assert client.get("npm") == client.get("npm")
    assert len(list(tmp_path.glob("*.json"))) == 1

