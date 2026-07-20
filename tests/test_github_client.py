from pathlib import Path

from src.ingestion.base import CachedJsonClient


def test_rate_limit_retry(tmp_path: Path) -> None:
    replies = iter([{"rate_limit_remaining": 0, "retry_after": 0}, {"items": [1]}])
    client = CachedJsonClient(tmp_path, lambda _url, _params: next(replies))
    assert client.get("github") == {"items": [1]}

