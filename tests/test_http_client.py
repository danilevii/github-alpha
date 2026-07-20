import json
from pathlib import Path

import httpx

from src.ingestion.http import HttpJsonClient


def test_http_cache_has_provenance_and_excludes_headers(tmp_path: Path) -> None:
    calls = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"value": 1}, headers={"etag": "abc"})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    subject = HttpJsonClient(tmp_path, {"Authorization": "Bearer secret"}, client=client)
    assert subject.get("https://example.test/data", {"q": "x"}) == {"value": 1}
    assert subject.get("https://example.test/data", {"q": "x"}) == {"value": 1}
    assert calls == 1
    envelope = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert envelope["response"]["etag"] == "abc"
    assert "secret" not in json.dumps(envelope)


def test_http_retry_is_bounded(tmp_path: Path) -> None:
    calls = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503 if calls == 1 else 200, json={"ok": True})
    subject = HttpJsonClient(tmp_path, {}, max_retries=2,
                             client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert subject.get("https://example.test/retry") == {"ok": True}
    assert calls == 2

