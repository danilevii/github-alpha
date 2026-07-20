from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


class HttpJsonClient:
    """Retrying HTTP client with immutable, provenance-rich response caching."""

    def __init__(self, cache_dir: Path, headers: dict[str, str], timeout: float = 30.0,
                 max_retries: int = 4, client: httpx.Client | None = None) -> None:
        self.cache_dir = cache_dir
        self.headers = headers
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = client or httpx.Client(timeout=timeout, follow_redirects=True)

    def _cache_path(self, url: str, params: dict[str, Any]) -> Path:
        identity = json.dumps({"url": url, "params": params}, sort_keys=True, separators=(",", ":"))
        return self.cache_dir / f"{hashlib.sha256(identity.encode()).hexdigest()}.json"

    def cache_reference(self, url: str, params: dict[str, Any] | None = None) -> Path:
        """Return the deterministic cache location without exposing request headers."""
        return self._cache_path(url, dict(params or {}))

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        params = dict(params or {})
        path = self._cache_path(url, params)
        if path.exists():
            envelope = json.loads(path.read_text(encoding="utf-8"))
            return envelope["body"]
        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            response = self.client.get(url, params=params, headers=self.headers)
            if response.status_code < 400 and response.status_code != 202:
                break
            if response.status_code not in {202, 403, 429, 500, 502, 503, 504} or attempt == self.max_retries:
                response.raise_for_status()
            retry_after = response.headers.get("retry-after")
            delay = min(float(retry_after) if retry_after else 2 ** attempt, 30.0)
            time.sleep(delay)
        if response is None:
            raise RuntimeError("HTTP request did not produce a response")
        body = response.json()
        envelope = {
            "request": {"url": url, "params": params},
            "response": {"status_code": response.status_code,
                         "etag": response.headers.get("etag"),
                         "last_modified": response.headers.get("last-modified")},
            "retrieved_at": datetime.now(UTC).isoformat(), "body": body,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation makes raw cache entries immutable under concurrent runs.
        try:
            with path.open("x", encoding="utf-8") as handle:
                json.dump(envelope, handle, sort_keys=True)
        except FileExistsError:
            pass
        return body

    def paginate(self, url: str, params: dict[str, Any] | None = None,
                 item_key: str | None = None, page_limit: int = 1000) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        seen: set[str] = set()
        for page in range(1, page_limit + 1):
            payload = self.get(url, {**(params or {}), "per_page": 100, "page": page})
            raw_items = payload.get(item_key, []) if item_key else payload
            if not isinstance(raw_items, list):
                raise TypeError(f"Expected list payload from {url}")
            for item in raw_items:
                identity = str(item.get("id") or item.get("sha") or json.dumps(item, sort_keys=True))
                if identity not in seen:
                    seen.add(identity)
                    output.append(item)
            if len(raw_items) < 100:
                return output
        raise RuntimeError(f"Pagination exceeded {page_limit} pages for {url}")
