from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BOT_PATTERNS = (r"\[bot\]$", r"^dependabot", r"^renovate", r"^github-actions$")


def is_bot(login: str | None) -> bool:
    if not login:
        return False
    return any(re.search(pattern, login, re.I) for pattern in BOT_PATTERNS)


def classify_contributor(login: str | None, email: str | None, domains: set[str]) -> str:
    if is_bot(login):
        return "bot"
    if email and "@" in email and email.rsplit("@", 1)[1].lower() in domains:
        return "employee"
    if email:
        return "external"
    return "unknown"


def contributor_concentration(counts: list[int]) -> float | None:
    total = sum(counts)
    return sum((count / total) ** 2 for count in counts) if total else None


def pull_request_metrics(prs: pd.DataFrame) -> dict[str, float | None]:
    if prs.empty:
        return {"merge_rate": None, "median_merge_hours": None}
    merged = prs[prs.merged_at.notna()].copy()
    merge_rate = len(merged) / len(prs)
    if merged.empty:
        return {"merge_rate": merge_rate, "median_merge_hours": None}
    duration = pd.to_datetime(merged.merged_at, utc=True) - pd.to_datetime(merged.created_at, utc=True)
    return {"merge_rate": merge_rate, "median_merge_hours": duration.dt.total_seconds().median() / 3600}


def issue_metrics(issues: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, float | None]:
    if issues.empty:
        return {"backlog": None, "median_age_days": None}
    opened = pd.to_datetime(issues.created_at, utc=True) <= cutoff
    closed_at = pd.to_datetime(issues.closed_at, utc=True, errors="coerce")
    active = issues[opened & (closed_at.isna() | (closed_at > cutoff))]
    ages = cutoff - pd.to_datetime(active.created_at, utc=True)
    return {"backlog": float(len(active)),
            "median_age_days": float(ages.dt.total_seconds().median() / 86400) if len(active) else 0.0}


@dataclass
class TrainOnlyIndexer:
    features: list[str]
    direction: np.ndarray
    scaler: StandardScaler | None = None

    def fit(self, data: pd.DataFrame) -> "TrainOnlyIndexer":
        self.scaler = StandardScaler().fit(data[self.features])
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("indexer must be fitted on a training fold")
        return (self.scaler.transform(data[self.features]) * self.direction).mean(axis=1)
