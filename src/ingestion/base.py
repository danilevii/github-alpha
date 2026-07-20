from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable


class CachedJsonClient:
    """Small transport-independent JSON client with immutable request caching."""

    def __init__(self, cache_dir: Path, transport: Callable[[str, dict[str, Any]], Any]) -> None:
        self.cache_dir = cache_dir
        self.transport = transport

    def _path(self, url: str, params: dict[str, Any]) -> Path:
        key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        path = self._path(url, params)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        response = self.transport(url, params)
        if isinstance(response, dict) and response.get("rate_limit_remaining") == 0:
            wait = max(0.0, float(response.get("retry_after", 0)))
            time.sleep(min(wait, 1.0))
            response = self.transport(url, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(response, sort_keys=True), encoding="utf-8")
        return response

    def paginate(self, url: str, params: dict[str, Any] | None = None) -> list[Any]:
        base = dict(params or {})
        page = 1
        output: list[Any] = []
        seen: set[str] = set()
        while True:
            payload = self.get(url, {**base, "page": page, "per_page": 100})
            items = payload.get("items", payload) if isinstance(payload, dict) else payload
            if not items:
                break
            for item in items:
                key = json.dumps(item, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    output.append(item)
            if len(items) < 100:
                break
            page += 1
        return output

