from pathlib import Path

from src.ingestion.base import CachedJsonClient


def test_requests_are_cached(tmp_path: Path) -> None:
    calls = []
    client = CachedJsonClient(tmp_path, lambda url, params: calls.append((url, params)) or {"ok": True})
    assert client.get("example", {"a": 1}) == {"ok": True}
    assert client.get("example", {"a": 1}) == {"ok": True}
    assert len(calls) == 1

