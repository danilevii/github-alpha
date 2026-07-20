from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from src.ingestion.github import GitHubClient
from src.ingestion.npm import NpmClient
from src.ingestion.sec import SEC_DATA, SecClient, point_in_time_quarters
from src.pipeline import ROOT, Check, _git_sha, _write_json, evaluate_models
from src.settings import LiveSettings

NY = ZoneInfo("America/New_York")


def pilot_companies() -> list[dict[str, Any]]:
    return yaml.safe_load((ROOT / "configs/companies.yaml").read_text(encoding="utf-8"))["pilot"]


def collect_financials(settings: LiveSettings) -> pd.DataFrame:
    tags = yaml.safe_load((ROOT / "configs/xbrl_tags.yaml").read_text(encoding="utf-8"))
    client = SecClient(settings.raw_dir / "sec", settings.sec_user_agent)
    frames: list[pd.DataFrame] = []
    for company in pilot_companies():
        cik, ticker = company["cik"], company["ticker"]
        payload = client.company_facts(cik)
        submissions = client.submissions(cik)
        concept, facts = client.concept_units(payload, tags["revenue_priority"])
        normalized = point_in_time_quarters(ticker, cik, concept, facts)
        recent = submissions.get("filings", {}).get("recent", {})
        accepted = dict(zip(recent.get("accessionNumber", []),
                            recent.get("acceptanceDateTime", []), strict=False))
        normalized["announcement_timestamp"] = normalized.accession_number.map(accepted)
        normalized["announcement_timestamp"] = pd.to_datetime(
            normalized.announcement_timestamp, utc=True, errors="coerce"
        ).fillna(normalized.filed)
        normalized["revenue"] = normalized.pop("value")
        normalized["xbrl_concept"] = concept
        normalized["source_path"] = client.http.cache_reference(
            f"{SEC_DATA}/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
        ).relative_to(ROOT).as_posix()
        normalized["is_synthetic"] = False
        frames.append(normalized)
    data = pd.concat(frames, ignore_index=True).sort_values(
        ["ticker", "fiscal_year", "fiscal_quarter", "filed"]
    )
    data["revenue_growth_yoy"] = data.groupby("ticker").revenue.pct_change(4)
    data["revenue_growth_acceleration"] = data.groupby("ticker").revenue_growth_yoy.diff()
    data["prior_revenue_growth"] = data.groupby("ticker").revenue_growth_yoy.shift(1)
    return data


def collect_github_weekly(settings: LiveSettings, start: str, end: str) -> pd.DataFrame:
    client = GitHubClient(settings.raw_dir / "github", settings.github_token)
    rows: list[dict[str, Any]] = []
    start_timestamp = pd.Timestamp(start, tz="UTC")
    end_timestamp = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    for company in pilot_companies():
        for repository in company["repositories"]:
            ownership_start = pd.Timestamp(repository["ownership_start"], tz="UTC")
            ownership_end = pd.Timestamp(repository["ownership_end"], tz="UTC") if repository["ownership_end"] else end_timestamp
            effective_start, effective_end = max(start_timestamp, ownership_start), min(end_timestamp, ownership_end)
            if effective_start > effective_end:
                continue
            statistics = client.contributor_statistics(repository["name"])
            for contributor_index, contributor in enumerate(statistics):
                identity = ((contributor.get("author") or {}).get("login")
                            or f"anonymous-{contributor_index}")
                for week in contributor.get("weeks", []):
                    if not week.get("c"):
                        continue
                    occurred = pd.to_datetime(week["w"], unit="s", utc=True) + pd.Timedelta(days=6)
                    if occurred < effective_start or occurred > effective_end:
                        continue
                    # One row per contributor-week; aggregation sums commit counts below.
                    rows.append({"ticker": company["ticker"], "repository": repository["name"],
                                 "occurred_at": occurred, "kind": "commit",
                                 "event_id": f"stats-{identity}-{week['w']}", "contributor": identity,
                                 "event_count": int(week["c"])})
            releases = client.releases_since(repository["name"], effective_start.isoformat())
            for release in releases:
                occurred = pd.to_datetime(release.get("published_at") or release.get("created_at"), utc=True)
                if pd.isna(occurred) or occurred < effective_start or occurred > effective_end:
                    continue
                rows.append({"ticker": company["ticker"], "repository": repository["name"],
                             "occurred_at": occurred, "kind": "release",
                             "event_id": f"release-{release['id']}", "contributor": None,
                             "event_count": 1})
    events = pd.DataFrame(rows).drop_duplicates(["repository", "event_id"])
    if events.empty:
        return pd.DataFrame(columns=["ticker", "repository", "week_end", "commits",
                                     "unique_contributors", "releases", "is_synthetic"])
    events["week_end"] = events.occurred_at.dt.tz_localize(None).dt.to_period("W-SUN").dt.end_time.dt.normalize()
    weekly = events.groupby(["ticker", "repository", "week_end"]).agg(
        commits=("event_count", lambda x: int(x[events.loc[x.index, "kind"] == "commit"].sum())),
        unique_contributors=("contributor", lambda x: x[x.notna()].nunique()),
        releases=("kind", lambda x: int((x == "release").sum())),
    ).reset_index()
    weekly["is_synthetic"] = False
    return weekly


def collect_npm_daily(settings: LiveSettings, start: str, end: str) -> pd.DataFrame:
    client = NpmClient(settings.raw_dir / "npm")
    rows: list[dict[str, Any]] = []
    for company in pilot_companies():
        for package in company["npm_packages"]:
            downloads = client.downloads(package, start, end)
            for item in downloads:
                rows.append({"ticker": company["ticker"], "package": package,
                             "date": pd.Timestamp(item["day"]), "downloads": item["downloads"],
                             "is_synthetic": False})
    return pd.DataFrame(rows).drop_duplicates(["package", "date"])


def _event_position(timestamp: pd.Timestamp, trading_dates: pd.Series) -> int | None:
    local = timestamp.tz_convert(NY)
    dates = pd.to_datetime(trading_dates).dt.date.to_numpy()
    target = local.date()
    if local.hour >= 16:
        candidates = np.flatnonzero(dates > target)
    else:
        candidates = np.flatnonzero(dates >= target)
    return int(candidates[0]) if len(candidates) else None


def build_live_panel(financials: pd.DataFrame, github: pd.DataFrame, npm: pd.DataFrame,
                     market: pd.DataFrame) -> pd.DataFrame:
    market = market.sort_values(["ticker", "date"]).copy()
    rows: list[dict[str, Any]] = []
    spy = market[market.ticker == "SPY"].reset_index(drop=True)
    for event in financials.itertuples(index=False):
        company_market = market[market.ticker == event.ticker].reset_index(drop=True)
        merged = company_market.merge(spy[["date", "adjusted_close"]], on="date", suffixes=("_company", "_spy"))
        position = _event_position(pd.Timestamp(event.announcement_timestamp), merged.date)
        if position is None or position < 1 or position + 1 >= len(merged):
            continue
        event_prices = merged.iloc[position - 1: position + 2]
        company_car = math.log(event_prices.adjusted_close_company.iloc[-1] / event_prices.adjusted_close_company.iloc[0])
        spy_car = math.log(event_prices.adjusted_close_spy.iloc[-1] / event_prices.adjusted_close_spy.iloc[0])
        cutoff = pd.Timestamp(event.announcement_timestamp) - pd.Timedelta(microseconds=1)
        window_start = cutoff - pd.Timedelta(days=90)
        prior_start, prior_end = window_start - pd.Timedelta(days=365), cutoff - pd.Timedelta(days=365)
        repo_dates = pd.to_datetime(github.week_end, utc=True)
        current = github[(github.ticker == event.ticker) & (repo_dates >= window_start) & (repo_dates <= cutoff)]
        prior = github[(github.ticker == event.ticker) & (repo_dates >= prior_start) & (repo_dates <= prior_end)]
        growth = {column: (
            float(np.log1p(current[column].sum()) - np.log1p(prior[column].sum()))
            if len(prior) else None
        ) for column in ("commits", "unique_contributors")}
        npm_dates = pd.to_datetime(npm.date, utc=True)
        npm_current = npm[(npm.ticker == event.ticker) & (npm_dates >= window_start) & (npm_dates <= cutoff)]
        npm_prior = npm[(npm.ticker == event.ticker) & (npm_dates >= prior_start) & (npm_dates <= prior_end)]
        npm_growth = (float(np.log1p(npm_current.downloads.sum()) - np.log1p(npm_prior.downloads.sum()))
                      if len(npm_current) and len(npm_prior) else None)
        pre_end = position - 1
        pre_start = max(0, pre_end - 63)
        prior_company_return = math.log(merged.adjusted_close_company.iloc[pre_end] / merged.adjusted_close_company.iloc[pre_start])
        prior_market_return = math.log(merged.adjusted_close_spy.iloc[pre_end] / merged.adjusted_close_spy.iloc[pre_start])
        rows.append({"ticker": event.ticker, "fiscal_year": event.fiscal_year,
                     "fiscal_quarter": event.fiscal_quarter, "quarter_end": event.end,
                     "announcement_timestamp": event.announcement_timestamp,
                     "prediction_cutoff_timestamp": cutoff, "revenue": event.revenue,
                     "revenue_growth_yoy": event.revenue_growth_yoy,
                     "revenue_growth_acceleration": event.revenue_growth_acceleration,
                     "announcement_car_3d": company_car - spy_car,
                     "commit_growth_90d": growth["commits"],
                     "unique_contributor_growth_90d": growth["unique_contributors"],
                     "release_count_90d": int(current.releases.sum()),
                     "npm_download_growth_90d": npm_growth,
                     "prior_revenue_growth": event.prior_revenue_growth,
                     "prior_3m_return": prior_company_return, "market_3m_return": prior_market_return,
                     "feature_window_start": window_start, "feature_window_end": cutoff,
                     "source_retrieved_at": datetime.now(UTC), "source_version": "live-v1",
                     "is_synthetic": False})
    return pd.DataFrame(rows)


def run_live_phase1(settings: LiveSettings, source_start: str, market_path: Path) -> list[Check]:
    started = datetime.now(UTC)
    output = ROOT / "artifacts/phase_1_live/outputs"
    output.mkdir(parents=True, exist_ok=True)
    financials = collect_financials(settings)
    market = pd.read_parquet(market_path)
    source_end = str(max(pd.to_datetime(market.date)).date())
    github = collect_github_weekly(settings, source_start, source_end)
    npm = collect_npm_daily(settings, source_start, source_end)
    panel = build_live_panel(financials, github, npm, market)
    processed = ROOT / "data/processed"
    financials.to_parquet(processed / "financials_live.parquet", index=False)
    github.to_parquet(processed / "github_weekly_live.parquet", index=False)
    npm.to_parquet(processed / "npm_daily_live.parquet", index=False)
    panel.to_parquet(processed / "pilot_panel_live.parquet", index=False)
    violations = panel[panel.feature_window_end >= panel.announcement_timestamp]
    valid_targets = panel.dropna(subset=["revenue_growth_yoy", "announcement_car_3d"])
    metrics = pd.DataFrame()
    if len(panel.dropna(subset=["revenue_growth_acceleration", "prior_revenue_growth"])) >= 20:
        metrics, predictions = evaluate_models(panel)
        metrics.to_csv(output / "model_comparison.csv", index=False)
        predictions.to_csv(output / "oos_predictions.csv", index=False)
    expected_repos = sum(len(company["repositories"]) for company in pilot_companies())
    checks = [
        Check("five_company_entity_map", financials.ticker.nunique() == 5, f"{financials.ticker.nunique()} companies"),
        Check("minimum_company_quarters", len(valid_targets) >= 40, f"{len(valid_targets)} valid event rows"),
        Check("sec_coverage", financials.groupby("ticker").revenue.count().min() >= 8,
              f"minimum {financials.groupby('ticker').revenue.count().min()} quarters"),
        Check("github_repository_coverage", github.repository.nunique() / expected_repos >= .9,
              f"{github.repository.nunique()}/{expected_repos}"),
        Check("npm_package_histories", npm.package.nunique() >= 3, f"{npm.package.nunique()} packages"),
        Check("point_in_time", violations.empty, f"{len(violations)} violations"),
        Check("target_coverage", len(valid_targets) / len(panel) >= .8 if len(panel) else False,
              f"{len(valid_targets)}/{len(panel)}"),
        Check("baseline_models", len(metrics) == 3, f"{len(metrics)} models"),
        Check("observed_only", not panel.empty and not panel.is_synthetic.any(), "no synthetic rows"),
    ]
    leakage = {"violations": len(violations), "data_mode": "observed",
               "feature_cutoff_rule": "feature_window_end < announcement_timestamp"}
    _write_json(output / "leakage_audit.json", leakage)
    phase = ROOT / "artifacts/phase_1_live"
    failed = [check for check in checks if not check.passed]
    _write_json(phase / "validation_report.json", {"checks": [check.__dict__ for check in checks]})
    _write_json(phase / "run_metadata.json", {"started_at": started, "completed_at": datetime.now(UTC),
        "data_mode": "observed", "source_start": source_start, "source_end": source_end,
        "git_commit": _git_sha()})
    _write_json(phase / "completion_report.json", {"phase": 1,
        "status": "passed" if not failed else "blocked", "empirical_gate_passed": not failed,
        "checks_total": len(checks), "checks_passed": len(checks) - len(failed),
        "checks_failed": len(failed), "failed_checks": [check.name for check in failed],
        "completed_at": datetime.now(UTC), "git_commit": _git_sha()})
    return checks


def audit_live_phase1_sources(sec_error: str | None = None) -> list[Check]:
    """Audit persisted observed inputs even when an upstream provider is unavailable."""
    processed = ROOT / "data/processed"
    market = pd.read_parquet(processed / "market_daily_live.parquet")
    github = pd.read_parquet(processed / "github_weekly_live.parquet")
    npm = pd.read_parquet(processed / "npm_daily_live.parquet")
    expected_repos = sum(len(company["repositories"]) for company in pilot_companies())
    expected_tickers = {company["ticker"] for company in pilot_companies()} | {"SPY"}
    financial_path = processed / "financials_live.parquet"
    financials = pd.read_parquet(financial_path) if financial_path.exists() else pd.DataFrame()
    checks = [
        Check("massive_market_coverage", set(market.ticker.unique()) == expected_tickers,
              f"{market.ticker.nunique()}/{len(expected_tickers)} tickers"),
        Check("massive_two_year_history", market.groupby("ticker").date.count().min() >= 490,
              f"minimum {market.groupby('ticker').date.count().min()} trading days"),
        Check("github_repository_coverage", github.repository.nunique() / expected_repos >= .9,
              f"{github.repository.nunique()}/{expected_repos} repositories"),
        Check("github_observed_only", not github.is_synthetic.any(), f"{len(github)} observed weekly rows"),
        Check("npm_package_histories", npm.package.nunique() >= 3,
              f"{npm.package.nunique()} packages, {len(npm)} daily rows"),
        Check("sec_financials", not financials.empty,
              "unavailable: " + (sec_error or "no normalized observed SEC file")),
    ]
    phase = ROOT / "artifacts/phase_1_live"
    _write_json(phase / "source_coverage.json", {
        "data_mode": "observed", "audited_at": datetime.now(UTC),
        "market": {"rows": len(market), "tickers": sorted(market.ticker.unique()),
                   "start": str(pd.to_datetime(market.date).min().date()),
                   "end": str(pd.to_datetime(market.date).max().date()), "provider": "Massive free"},
        "github": {"rows": len(github), "repositories": github.repository.nunique(),
                   "method": "GitHub contributor statistics and releases",
                   "limitations": ["merge commits excluded", "empty commits excluded",
                                   "large-repository additions/deletions may be zeroed by GitHub"]},
        "npm": {"rows": len(npm), "packages": npm.package.nunique()},
        "sec": {"available": not financials.empty, "error": sec_error},
    })
    failed = [check for check in checks if not check.passed]
    _write_json(phase / "validation_report.json", {"checks": [check.__dict__ for check in checks]})
    _write_json(phase / "completion_report.json", {"phase": 1, "status": "passed" if not failed else "blocked",
        "empirical_gate_passed": not failed, "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed), "checks_failed": len(failed),
        "failed_checks": [check.name for check in failed], "completed_at": datetime.now(UTC),
        "smallest_unblock": "Run the SEC collector from an IP permitted by sec.gov and copy the immutable raw cache"
        if any(check.name == "sec_financials" for check in failed) else None})
    return checks
