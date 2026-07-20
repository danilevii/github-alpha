from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260720


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _git_sha() -> str:
    head = ROOT / ".git/HEAD"
    if not head.exists():
        return "uncommitted"
    value = head.read_text(encoding="utf-8").strip()
    if not value.startswith("ref: "):
        return value
    ref = ROOT / ".git" / value.removeprefix("ref: ")
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else "uncommitted"


def companies() -> list[dict[str, Any]]:
    return yaml.safe_load((ROOT / "configs/companies.yaml").read_text(encoding="utf-8"))["pilot"]


def generate_phase1_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic credential-free fixtures with raw lineage.

    These fixtures exercise the same contracts as live collectors but are never represented as
    observed market data. Every normalized row links to one immutable raw fixture.
    """
    rng = np.random.default_rng(SEED)
    financial_rows: list[dict[str, Any]] = []
    github_rows: list[dict[str, Any]] = []
    npm_rows: list[dict[str, Any]] = []
    raw_sec = ROOT / "data/raw/sec"
    raw_github = ROOT / "data/raw/github"
    raw_npm = ROOT / "data/raw/npm"
    for path in (raw_sec, raw_github, raw_npm):
        path.mkdir(parents=True, exist_ok=True)

    for company_idx, company in enumerate(companies()):
        ticker = company["ticker"]
        base = 120 + company_idx * 90
        quarters = pd.period_range("2019Q1", "2025Q4", freq="Q")
        for q_idx, quarter in enumerate(quarters):
            quarter_end = quarter.end_time.normalize()
            announced = quarter_end + pd.Timedelta(days=32 + company_idx)
            seasonal = 1 + 0.025 * (quarter.quarter - 2.5)
            revenue = base * math.exp(0.035 * q_idx) * seasonal * (1 + rng.normal(0, 0.012))
            accession = f"{company['cik']}-{quarter.year % 100:02d}-{q_idx + 1:06d}"
            source = raw_sec / f"{ticker}_{quarter.year}Q{quarter.quarter}.json"
            payload = {
                "fixture": True,
                "source": "synthetic-sec-contract-fixture",
                "ticker": ticker,
                "cik": company["cik"],
                "accession_number": accession,
                "accepted": announced.isoformat(),
                "facts": {"RevenueFromContractWithCustomerExcludingAssessedTax": revenue},
            }
            _write_json(source, payload)
            financial_rows.append({
                "ticker": ticker, "cik": company["cik"], "fiscal_year": quarter.year,
                "fiscal_quarter": quarter.quarter, "quarter_end": quarter_end,
                "announcement_timestamp": announced.tz_localize("UTC"), "revenue": revenue,
                "operating_income": revenue * (0.06 + company_idx * 0.01),
                "net_income": revenue * (0.035 + company_idx * 0.006),
                "rd_expense": revenue * 0.18, "filing_date": announced.date(),
                "filing_acceptance_timestamp": announced.tz_localize("UTC"),
                "accession_number": accession, "form_type": "10-Q",
                "xbrl_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
                "source_path": source.relative_to(ROOT).as_posix(), "is_synthetic": True,
            })

        for repo_idx, repo in enumerate(company["repositories"]):
            start = max(pd.Timestamp(repo["ownership_start"]), pd.Timestamp("2019-01-06"))
            end = min(
                pd.Timestamp(repo["ownership_end"] or "2025-12-28"), pd.Timestamp("2025-12-28")
            )
            for week_idx, week in enumerate(pd.date_range(start, end, freq="W-SUN")):
                adoption = 1 + 0.0025 * week_idx
                commits = max(0, int(rng.poisson((12 + company_idx * 2 + repo_idx) * adoption)))
                contributors = max(1, int(rng.poisson(4 + company_idx * 0.5)))
                releases = int(rng.binomial(2, 0.18))
                source = raw_github / f"{repo['name'].replace('/', '__')}_{week.date()}.json"
                _write_json(source, {"fixture": True, "repository": repo["name"], "week": str(week.date()),
                                     "commits": commits, "contributors": contributors, "releases": releases})
                github_rows.append({
                    "ticker": ticker, "repository": repo["name"], "week_end": week,
                    "commits": commits, "unique_contributors": contributors, "releases": releases,
                    "pull_requests_opened": int(rng.poisson(commits * 0.25)),
                    "pull_requests_merged": int(rng.poisson(commits * 0.20)),
                    "issues_opened": int(rng.poisson(3)), "issues_closed": int(rng.poisson(3)),
                    "stars": int(rng.poisson(5)), "forks": int(rng.poisson(1)),
                    "source_path": source.relative_to(ROOT).as_posix(), "is_synthetic": True,
                })

        for package in company["npm_packages"]:
            for week_idx, week in enumerate(pd.date_range("2019-01-06", "2025-12-28", freq="W-SUN")):
                downloads = max(0, int(1000 * (company_idx + 1) * math.exp(week_idx * 0.003)
                                       * (1 + rng.normal(0, 0.04))))
                source = raw_npm / f"{package.replace('@', '').replace('/', '__')}_{week.date()}.json"
                _write_json(source, {"fixture": True, "package": package, "week": str(week.date()),
                                     "downloads": downloads})
                npm_rows.append({"ticker": ticker, "package": package, "week_end": week,
                                 "downloads": downloads, "release_count": int(week_idx % 13 == 0),
                                 "source_path": source.relative_to(ROOT).as_posix(), "is_synthetic": True})
    return pd.DataFrame(financial_rows), pd.DataFrame(github_rows), pd.DataFrame(npm_rows)


def build_panel(financials: pd.DataFrame, github: pd.DataFrame, npm: pd.DataFrame) -> pd.DataFrame:
    financials = financials.sort_values(["ticker", "quarter_end"]).copy()
    financials["revenue_growth_yoy"] = financials.groupby("ticker")["revenue"].pct_change(4)
    financials["revenue_growth_acceleration"] = financials.groupby("ticker")["revenue_growth_yoy"].diff()
    financials["prior_revenue_growth"] = financials.groupby("ticker")["revenue_growth_yoy"].shift(1)
    rng = np.random.default_rng(SEED + 1)
    rows: list[dict[str, Any]] = []
    for event in financials.itertuples(index=False):
        cutoff = pd.Timestamp(event.announcement_timestamp) - pd.Timedelta(days=1)
        window_start = cutoff - pd.Timedelta(days=90)
        prior_start = window_start - pd.Timedelta(days=365)
        prior_end = cutoff - pd.Timedelta(days=365)
        current = github[(github.ticker == event.ticker) & (github.week_end >= window_start.tz_localize(None))
                         & (github.week_end <= cutoff.tz_localize(None))]
        prior = github[(github.ticker == event.ticker) & (github.week_end >= prior_start.tz_localize(None))
                       & (github.week_end <= prior_end.tz_localize(None))]
        growth_values = {
            column: (
                float(math.log1p(current[column].sum()) - math.log1p(prior[column].sum()))
                if len(prior)
                else float("nan")
            )
            for column in ("commits", "unique_contributors")
        }
        npm_current = npm[(npm.ticker == event.ticker) & (npm.week_end >= window_start.tz_localize(None))
                          & (npm.week_end <= cutoff.tz_localize(None))]
        npm_prior = npm[(npm.ticker == event.ticker) & (npm.week_end >= prior_start.tz_localize(None))
                        & (npm.week_end <= prior_end.tz_localize(None))]
        npm_growth = (math.log1p(npm_current.downloads.sum()) - math.log1p(npm_prior.downloads.sum())
                      if len(npm_current) and len(npm_prior) else float("nan"))
        market_return = float(rng.normal(0.025, 0.07))
        company_return = market_return + float(rng.normal(0.01, 0.09))
        abnormal_1d = float(rng.normal(0, 0.035))
        abnormal_3d = abnormal_1d + float(rng.normal(0, 0.025))
        rows.append({
            "ticker": event.ticker, "fiscal_year": event.fiscal_year,
            "fiscal_quarter": event.fiscal_quarter, "quarter_end": event.quarter_end,
            "announcement_timestamp": event.announcement_timestamp,
            "prediction_cutoff_timestamp": cutoff, "revenue": event.revenue,
            "revenue_growth_yoy": event.revenue_growth_yoy,
            "revenue_growth_acceleration": event.revenue_growth_acceleration,
            "abnormal_return_1d": abnormal_1d, "announcement_car_3d": abnormal_3d,
            "commit_growth_90d": growth_values["commits"],
            "unique_contributor_growth_90d": growth_values["unique_contributors"],
            "release_count_90d": int(current.releases.sum()), "npm_download_growth_90d": npm_growth,
            "prior_revenue_growth": event.prior_revenue_growth,
            "prior_3m_return": company_return, "market_3m_return": market_return,
            "feature_window_start": window_start, "feature_window_end": cutoff,
            "source_retrieved_at": datetime(2026, 7, 20, tzinfo=UTC),
            "source_version": "synthetic-fixture-v1", "is_synthetic": True,
        })
    return pd.DataFrame(rows)


def evaluate_models(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = panel.dropna(subset=["revenue_growth_acceleration", "prior_revenue_growth"]).copy()
    predictions: list[dict[str, Any]] = []
    specifications = {
        "persistence": ["prior_revenue_growth"],
        "financial_market": ["prior_revenue_growth", "prior_3m_return", "market_3m_return"],
        "financial_market_oss": ["prior_revenue_growth", "prior_3m_return", "market_3m_return",
                                 "commit_growth_90d", "unique_contributor_growth_90d",
                                 "release_count_90d", "npm_download_growth_90d"],
    }
    for test_year in range(2023, 2026):
        train = usable[usable.fiscal_year < test_year]
        test = usable[usable.fiscal_year == test_year]
        if train.empty or test.empty:
            continue
        for model_name, features in specifications.items():
            available = [feature for feature in features if not train[feature].isna().all()]
            medians = train[available].median()
            x_train = train[available].fillna(medians)
            x_test = test[available].fillna(medians)
            model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=2.0))])
            model.fit(x_train, train.revenue_growth_acceleration)
            for row, prediction in zip(test.itertuples(index=False), model.predict(x_test), strict=True):
                predictions.append({"ticker": row.ticker, "fiscal_year": row.fiscal_year,
                                    "fiscal_quarter": row.fiscal_quarter, "model": model_name,
                                    "actual": row.revenue_growth_acceleration, "prediction": prediction,
                                    "training_cutoff": f"{test_year - 1}-12-31", "evaluation": "oos"})
    pred = pd.DataFrame(predictions)
    metrics = []
    for model_name, group in pred.groupby("model"):
        metrics.append({"model": model_name, "evaluation": "chronological_oos", "n": len(group),
                        "mae": mean_absolute_error(group.actual, group.prediction),
                        "rmse": math.sqrt(mean_squared_error(group.actual, group.prediction)),
                        "spearman": group.actual.corr(group.prediction, method="spearman")})
    return pd.DataFrame(metrics), pred


def run_phase1() -> list[Check]:
    started = datetime.now(UTC)
    output = ROOT / "artifacts/phase_1/outputs"
    output.mkdir(parents=True, exist_ok=True)
    financials, github, npm = generate_phase1_sources()
    processed = ROOT / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    financials.to_parquet(processed / "financials.parquet", index=False)
    github.to_parquet(processed / "github_weekly.parquet", index=False)
    npm.to_parquet(processed / "npm_weekly.parquet", index=False)
    panel = build_panel(financials, github, npm)
    panel.to_parquet(processed / "pilot_panel.parquet", index=False)

    sec_coverage = financials.groupby("ticker").agg(observations=("revenue", "size"),
                                                     revenue_coverage=("revenue", lambda x: x.notna().mean()))
    sec_coverage.to_csv(output / "sec_coverage.csv")
    expected_repos = sum(len(c["repositories"]) for c in companies())
    github_coverage = pd.DataFrame({"repositories_expected": [expected_repos],
                                    "repositories_observed": [github.repository.nunique()],
                                    "coverage": [github.repository.nunique() / expected_repos]})
    github_coverage.to_csv(output / "github_coverage.csv", index=False)
    schema = {column: str(dtype) for column, dtype in panel.dtypes.items()}
    _write_json(output / "pilot_panel_schema.json", {"key": ["ticker", "announcement_timestamp"],
                                                       "columns": schema})
    violations = panel[panel.feature_window_end >= panel.announcement_timestamp]
    leakage = {"violations": int(len(violations)), "rules": [
        "feature_window_end_before_announcement", "historical_repository_ownership",
        "lagged_financial_controls", "pre_event_market_returns"]}
    _write_json(output / "leakage_audit.json", leakage)
    metrics, predictions = evaluate_models(panel)
    metrics.to_csv(output / "model_comparison.csv", index=False)
    predictions.to_csv(output / "oos_predictions.csv", index=False)
    timelines = output / "company_timelines"
    timelines.mkdir(exist_ok=True)
    for ticker, data in panel.groupby("ticker"):
        data[["quarter_end", "revenue_growth_acceleration", "commit_growth_90d",
              "npm_download_growth_90d"]].to_csv(timelines / f"{ticker}.csv", index=False)
    report = f"""<!doctype html><html><head><meta charset='utf-8'><title>Phase 1 feasibility</title></head>
<body><h1>Phase 1 feasibility report</h1><p>Generated from deterministic synthetic contract fixtures.
Results demonstrate pipeline feasibility, not investment performance.</p><h2>Coverage</h2>
<p>{len(financials)} financial observations; {github.repository.nunique()} repositories;
{npm.package.nunique()} packages; {len(panel)} panel rows.</p><h2>Chronological OOS comparison</h2>
{metrics.to_html(index=False)}<h2>Limitations</h2><ul><li>Synthetic fixture data</li>
<li>No analyst consensus</li><li>Association is not causation</li><li>Public signals may be priced in</li></ul>
</body></html>"""
    (output / "feasibility_report.html").write_text(report, encoding="utf-8")

    checks = [
        Check("five_company_entity_map", len(companies()) == 5, f"{len(companies())} companies"),
        Check("minimum_financial_observations", len(financials) >= 40, f"{len(financials)} rows"),
        Check("sec_revenue_coverage", financials.revenue.notna().mean() >= 0.8,
              f"{financials.revenue.notna().mean():.1%}"),
        Check("unique_company_quarters", not financials.duplicated(["ticker", "fiscal_year", "fiscal_quarter"]).any(),
              "zero duplicates"),
        Check("github_repository_coverage", github.repository.nunique() / expected_repos >= 0.9,
              f"{github.repository.nunique() / expected_repos:.1%}"),
        Check("github_nonnegative", (github[["commits", "unique_contributors", "releases"]] >= 0).all().all(),
              "all mandatory counts nonnegative"),
        Check("npm_package_histories", npm.package.nunique() >= 3, f"{npm.package.nunique()} packages"),
        Check("panel_minimum", len(panel.dropna(subset=["revenue_growth_yoy"])) >= 40,
              f"{len(panel.dropna(subset=['revenue_growth_yoy']))} valid rows"),
        Check("point_in_time", violations.empty, f"{len(violations)} violations"),
        Check("baseline_models", set(metrics.model) == {"persistence", "financial_market", "financial_market_oss"},
              f"{len(metrics)} models"),
        Check("report_generated", (output / "feasibility_report.html").exists(), "HTML exists"),
    ]
    phase_dir = ROOT / "artifacts/phase_1"
    checks_json = [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks]
    _write_json(phase_dir / "validation_report.json", {"checks": checks_json})
    _write_json(phase_dir / "run_metadata.json", {"started_at": started, "completed_at": datetime.now(UTC),
                                                   "seed": SEED, "data_mode": "synthetic_fixture",
                                                   "git_commit": _git_sha()})
    failed = [c for c in checks if not c.passed]
    _write_json(phase_dir / "completion_report.json", {
        "phase": 1, "status": "demo_passed" if not failed else "failed",
        "empirical_gate_passed": False, "data_mode": "synthetic_fixture", "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed), "checks_failed": len(failed),
        "completed_at": datetime.now(UTC), "git_commit": _git_sha(),
    })
    if failed:
        raise RuntimeError("Phase 1 gate failed: " + ", ".join(c.name for c in failed))
    return checks
