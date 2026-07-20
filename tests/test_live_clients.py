from pathlib import Path

import httpx

from src.ingestion.github import GitHubClient
from src.ingestion.npm import NpmClient
from src.ingestion.sec import SecClient


def test_provider_urls_and_auth_are_correct(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "commits" in request.url.path:
            return httpx.Response(200, json=[])
        if "downloads" in request.url.host:
            return httpx.Response(200, json={"downloads": []})
        return httpx.Response(200, json={"facts": {}})
    transport = httpx.MockTransport(handler)
    GitHubClient(tmp_path / "gh", "token", httpx.Client(transport=transport)).commits(
        "owner/repo", "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z")
    NpmClient(tmp_path / "npm", httpx.Client(transport=transport)).downloads(
        "@scope/package", "2024-01-01", "2024-02-01")
    SecClient(tmp_path / "sec", "App test@example.com", httpx.Client(transport=transport)).company_facts("1")
    assert requests[0].headers["authorization"] == "Bearer token"
    assert requests[1].url.raw_path.endswith(b"/%40scope%2Fpackage")
    assert requests[2].headers["user-agent"] == "App test@example.com"
