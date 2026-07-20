from __future__ import annotations

import pandas as pd


def event_window(announcement: pd.Timestamp, trading_days: pd.DatetimeIndex, before: int, after: int) -> pd.DatetimeIndex:
    """Return a trading-day window; after-close/weekend events map to the next session."""
    announcement = pd.Timestamp(announcement).tz_localize(None)
    eligible = trading_days[trading_days.normalize() >= announcement.normalize()]
    if len(eligible) == 0:
        raise ValueError("announcement is outside the trading calendar")
    event_day = eligible[0]
    position = trading_days.get_loc(event_day)
    start, stop = position - before, position + after + 1
    if start < 0 or stop > len(trading_days):
        raise ValueError("insufficient trading days for event window")
    return trading_days[start:stop]


def abnormal_return(company_returns: pd.Series, benchmark_returns: pd.Series) -> float | None:
    aligned = pd.concat([company_returns.rename("company"), benchmark_returns.rename("benchmark")], axis=1)
    if aligned.isna().any().any() or aligned.empty:
        return None
    return float((aligned.company - aligned.benchmark).sum())

