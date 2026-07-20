from __future__ import annotations

from typing import Any
from urllib.parse import quote

import pandas as pd

from src.ingestion.http import HttpJsonClient

NPM_DOWNLOADS = "https://api.npmjs.org/downloads"


class NpmClient:
    def __init__(self, cache_dir: Any, client: Any = None) -> None:
        self.http = HttpJsonClient(cache_dir, {"User-Agent": "github-earnings-alpha"}, client=client)

    def downloads(self, package: str, start: str, end: str) -> list[dict[str, Any]]:
        encoded = quote(package, safe="")
        start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
        output: list[dict[str, Any]] = []
        cursor = start_date
        while cursor <= end_date:
            chunk_end = min(cursor + pd.Timedelta(days=364), end_date)
            period = f"{cursor.date()}:{chunk_end.date()}"
            payload = self.http.get(f"{NPM_DOWNLOADS}/range/{period}/{encoded}")
            output.extend(payload.get("downloads", []))
            cursor = chunk_end + pd.Timedelta(days=1)
        deduplicated = {row["day"]: row for row in output}
        return [deduplicated[day] for day in sorted(deduplicated)]

    def package_metadata(self, package: str) -> dict[str, Any]:
        encoded = quote(package, safe="")
        return self.http.get(f"https://registry.npmjs.org/{encoded}")



def complete_daily_downloads(data: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    source = data.copy()
    source["date"] = pd.to_datetime(source["date"])
    return dates.merge(source, on="date", how="left").sort_values("date").reset_index(drop=True)
