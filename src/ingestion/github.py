from __future__ import annotations

from typing import Any

import pandas as pd

from src.ingestion.http import HttpJsonClient

GITHUB_API = "https://api.github.com"


class GitHubClient:
    def __init__(self, cache_dir: Any, token: str, client: Any = None) -> None:
        headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "github-earnings-alpha"}
        self.http = HttpJsonClient(cache_dir, headers, client=client)

    def commits(self, repository: str, since: str, until: str) -> list[dict[str, Any]]:
        return self.http.paginate(f"{GITHUB_API}/repos/{repository}/commits",
                                  {"since": since, "until": until})

    def pull_requests(self, repository: str) -> list[dict[str, Any]]:
        return self.http.paginate(f"{GITHUB_API}/repos/{repository}/pulls",
                                  {"state": "all", "sort": "created", "direction": "asc"})

    def issues(self, repository: str, since: str) -> list[dict[str, Any]]:
        # GitHub's issues endpoint includes PRs; callers must exclude rows containing pull_request.
        return self.http.paginate(f"{GITHUB_API}/repos/{repository}/issues",
                                  {"state": "all", "since": since, "sort": "created", "direction": "asc"})

    def releases(self, repository: str) -> list[dict[str, Any]]:
        return self.http.paginate(f"{GITHUB_API}/repos/{repository}/releases")

    def releases_since(self, repository: str, since: str) -> list[dict[str, Any]]:
        cutoff = pd.Timestamp(since)
        output: list[dict[str, Any]] = []
        url = f"{GITHUB_API}/repos/{repository}/releases"
        for page in range(1, 1001):
            items = self.http.get(url, {"per_page": 100, "page": page})
            if not isinstance(items, list):
                raise TypeError(f"Expected release list for {repository}")
            if not items:
                return output
            output.extend(items)
            dates = [pd.to_datetime(item.get("published_at") or item.get("created_at"), utc=True)
                     for item in items]
            if len(items) < 100 or (dates and min(dates) < cutoff):
                return output
        raise RuntimeError(f"Release pagination exceeded safety bound for {repository}")

    def contributor_statistics(self, repository: str) -> list[dict[str, Any]]:
        payload = self.http.get(f"{GITHUB_API}/repos/{repository}/stats/contributors")
        if not isinstance(payload, list):
            raise TypeError(f"Expected contributor statistics list for {repository}")
        return payload


def aggregate_weekly(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    data = events.drop_duplicates("event_id").copy()
    data["occurred_at"] = pd.to_datetime(data["occurred_at"], utc=True)
    naive = data.occurred_at.dt.tz_localize(None)
    data["week_end"] = naive.dt.to_period("W-SUN").dt.end_time.dt.normalize()
    counts = data.pivot_table(index=["repository", "week_end"], columns="kind", values="event_id",
                              aggfunc="count", fill_value=0).reset_index()
    counts.columns.name = None
    return counts


def filter_ownership(activity: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    dates = pd.to_datetime(activity["week_end"])
    mask = dates >= pd.Timestamp(start)
    if end:
        mask &= dates <= pd.Timestamp(end)
    return activity.loc[mask].copy()
