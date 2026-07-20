from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import yaml

from src.ingestion.github import GitHubClient
from src.ingestion.market import MassiveClient, load_adjusted_prices
from src.ingestion.npm import NpmClient
from src.ingestion.sec import SecClient
from src.pipeline import ROOT, _write_json
from src.settings import LiveSettings


def _pilot() -> list[dict[str, Any]]:
    return yaml.safe_load((ROOT / "configs/companies.yaml").read_text(encoding="utf-8"))["pilot"]


def preflight(settings: LiveSettings) -> dict[str, Any]:
    prices = load_adjusted_prices(settings.market_data_path) if settings.market_data_path else None
    required_tickers = {company["ticker"] for company in _pilot()} | {"SPY"}
    present = set(prices.ticker.unique()) if prices is not None else set()
    if prices is not None:
        missing = sorted(required_tickers - present)
        if missing:
            raise ValueError(f"Market data missing pilot tickers/benchmark: {missing}")
    report = {"status": "ready", "checked_at": datetime.now(UTC).isoformat(),
              "github_token_present": bool(settings.github_token),
              "sec_user_agent_compliant": "@" in settings.sec_user_agent,
              "market_provider": "file" if prices is not None else "massive",
              "market_rows": len(prices) if prices is not None else None,
              "market_tickers": sorted(present), "massive_api_key_present": bool(settings.massive_api_key),
              "raw_directory": str(settings.raw_dir)}
    _write_json(ROOT / "artifacts/live_preflight.json", report)
    return report


def collect_market(settings: LiveSettings, tickers: list[str], start: str, end: str) -> pd.DataFrame:
    if settings.market_data_path:
        data = load_adjusted_prices(settings.market_data_path)
        return data[data.ticker.isin(tickers) & data.date.between(start, end)].copy()
    client = MassiveClient(settings.raw_dir / "massive", settings.massive_api_key)
    data = client.collect(tickers, start, end)
    output = ROOT / "data/processed/market_daily_live.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output, index=False)
    return data


def collect_pilot(settings: LiveSettings, start: str, end: str) -> dict[str, Any]:
    """Collect raw pilot inputs without transforming or certifying research gates."""
    preflight(settings)
    sec = SecClient(settings.raw_dir / "sec", settings.sec_user_agent)
    github = GitHubClient(settings.raw_dir / "github", settings.github_token)
    npm = NpmClient(settings.raw_dir / "npm")
    manifest: dict[str, Any] = {"started_at": datetime.now(UTC).isoformat(), "start": start,
                                "end": end, "companies": {}}
    for company in _pilot():
        company_result: dict[str, Any] = {}
        facts = sec.company_facts(company["cik"])
        submissions = sec.submissions(company["cik"])
        company_result["sec_entity_name"] = facts.get("entityName")
        company_result["sec_recent_filings"] = len(submissions.get("filings", {}).get("recent", {}).get("accessionNumber", []))
        repositories: dict[str, dict[str, Any]] = {}
        for repository in company["repositories"]:
            name = repository["name"]
            effective_start = max(pd.Timestamp(start), pd.Timestamp(repository["ownership_start"]))
            effective_end = min(pd.Timestamp(end), pd.Timestamp(repository["ownership_end"] or end))
            if effective_start > effective_end:
                repositories[name] = {"skipped": "outside ownership window"}
                continue
            since = effective_start.tz_localize("UTC").isoformat()
            until = effective_end.tz_localize("UTC").isoformat()
            repositories[name] = {
                "commits": len(github.commits(name, since, until)),
                "pull_requests": len(github.pull_requests(name)),
                "issues": len([item for item in github.issues(name, since) if "pull_request" not in item]),
                "releases": len(github.releases(name)), "ownership_filtered": True,
            }
        company_result["repositories"] = repositories
        company_result["npm"] = {package: {
            "downloads": len(npm.downloads(package, start, end)),
            "versions": len(npm.package_metadata(package).get("versions", {})),
        } for package in company["npm_packages"]}
        manifest["companies"][company["ticker"]] = company_result
    manifest["completed_at"] = datetime.now(UTC).isoformat()
    serialized = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
    _write_json(ROOT / "artifacts/live_collection_manifest.json", manifest)
    return manifest
