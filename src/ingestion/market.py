from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.ingestion.http import HttpJsonClient

REQUIRED = {"ticker", "date", "adjusted_close", "source", "retrieved_at"}
MASSIVE_API = "https://api.massive.com"


class CallRateLimiter:
    """Sliding-window limiter; default permits two calls in any 60 seconds."""

    def __init__(self, calls: int = 2, period_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep) -> None:
        self.calls = calls
        self.period_seconds = period_seconds
        self.clock = clock
        self.sleeper = sleeper
        self.history: deque[float] = deque()

    def acquire(self) -> None:
        now = self.clock()
        while self.history and self.history[0] <= now - self.period_seconds:
            self.history.popleft()
        if len(self.history) >= self.calls:
            delay = max(0.0, self.period_seconds - (now - self.history[0]) + 0.05)
            self.sleeper(delay)
            now = self.clock()
            while self.history and self.history[0] <= now - self.period_seconds:
                self.history.popleft()
        self.history.append(now)


class MassiveClient:
    def __init__(self, cache_dir: Path, api_key: str, client: httpx.Client | None = None,
                 limiter: CallRateLimiter | None = None) -> None:
        self.http = HttpJsonClient(cache_dir, {"Authorization": f"Bearer {api_key}",
                                               "User-Agent": "github-earnings-alpha"}, client=client)
        self.limiter = limiter or CallRateLimiter()

    def daily_bars(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        url = f"{MASSIVE_API}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
        params = {"adjusted": "true", "sort": "asc", "limit": 50000}
        if not self.http.cache_reference(url, params).exists():
            self.limiter.acquire()
        payload: dict[str, Any] = self.http.get(url, params)
        if payload.get("status") not in {"OK", "DELAYED"}:
            raise RuntimeError(f"Massive returned status {payload.get('status')} for {ticker}")
        retrieved_at = datetime.now(UTC)
        rows = [{"ticker": ticker, "date": pd.to_datetime(item["t"], unit="ms", utc=True).date(),
                 "adjusted_close": item["c"], "open": item["o"], "high": item["h"],
                 "low": item["l"], "volume": item["v"], "source": "massive_adjusted_aggs",
                 "retrieved_at": retrieved_at, "request_id": payload.get("request_id")}
                for item in payload.get("results", [])]
        return pd.DataFrame(rows)

    def collect(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        frames = [self.daily_bars(ticker, start, end) for ticker in tickers]
        nonempty = [frame for frame in frames if not frame.empty]
        if not nonempty:
            return pd.DataFrame(columns=sorted(REQUIRED))
        data = pd.concat(nonempty, ignore_index=True)
        if set(data.ticker.unique()) != set(tickers):
            missing = sorted(set(tickers) - set(data.ticker.unique()))
            raise RuntimeError(f"Massive returned no bars for: {missing}")
        return data


def load_adjusted_prices(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Market data missing columns: {sorted(missing)}")
    data["date"] = pd.to_datetime(data.date, errors="raise")
    data["retrieved_at"] = pd.to_datetime(data.retrieved_at, utc=True, errors="raise")
    if data.duplicated(["ticker", "date"]).any():
        raise ValueError("Market data contains duplicate ticker-date rows")
    if data.adjusted_close.isna().any() or (data.adjusted_close <= 0).any():
        raise ValueError("Adjusted prices must be positive and non-null")
    return data.sort_values(["ticker", "date"]).reset_index(drop=True)
