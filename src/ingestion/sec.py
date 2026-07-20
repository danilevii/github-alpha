from __future__ import annotations

from typing import Any

import pandas as pd

from src.ingestion.http import HttpJsonClient

SEC_DATA = "https://data.sec.gov"


class SecClient:
    def __init__(self, cache_dir: Any, user_agent: str, client: Any = None) -> None:
        self.http = HttpJsonClient(cache_dir, {"User-Agent": user_agent,
                                               "Accept-Encoding": "gzip, deflate"}, client=client)

    def company_facts(self, cik: str) -> dict[str, Any]:
        return self.http.get(f"{SEC_DATA}/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json")

    def submissions(self, cik: str) -> dict[str, Any]:
        return self.http.get(f"{SEC_DATA}/submissions/CIK{cik.zfill(10)}.json")

    @staticmethod
    def concept_units(payload: dict[str, Any], concepts: list[str]) -> tuple[str, list[dict[str, Any]]]:
        us_gaap = payload.get("facts", {}).get("us-gaap", {})
        for concept in concepts:
            fact = us_gaap.get(concept)
            if fact:
                units = fact.get("units", {})
                values: list[dict[str, Any]] = units.get("USD") or next(iter(units.values()), [])
                return concept, values
        return "", []


def quarterly_from_facts(ticker: str, cik: str, facts: list[dict[str, Any]]) -> pd.DataFrame:
    """Select earliest filed discrete-quarter facts while retaining lineage."""
    rows = pd.DataFrame(facts)
    if rows.empty:
        return rows
    rows["filed"] = pd.to_datetime(rows["filed"], utc=True)
    rows["start"] = pd.to_datetime(rows["start"])
    rows["end"] = pd.to_datetime(rows["end"])
    rows["duration_days"] = (rows["end"] - rows["start"]).dt.days + 1
    rows = rows[(rows.form.isin(["10-Q", "10-K"])) & rows.fp.isin(["Q1", "Q2", "Q3", "FY"])]
    rows = rows[rows.duration_days.between(70, 110)]
    rows = rows.sort_values("filed").drop_duplicates(["fy", "fp"], keep="first")
    rows["ticker"] = ticker
    rows["cik"] = cik
    return rows.reset_index(drop=True)


def point_in_time_quarters(ticker: str, cik: str, concept: str,
                           facts: list[dict[str, Any]]) -> pd.DataFrame:
    """Select discrete calendar-quarter frames and the earliest filed version."""
    rows = pd.DataFrame(facts)
    columns = ["ticker", "cik", "concept", "fiscal_year", "fiscal_quarter", "start", "end",
               "filed", "accepted", "accession_number", "form_type", "value", "frame"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    required = {"frame", "start", "end", "filed", "val", "accn", "form"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"SEC facts missing fields: {sorted(missing)}")
    matched = rows.frame.fillna("").str.extract(r"^CY(?P<year>\d{4})Q(?P<quarter>[1-4])$")
    rows = rows[matched.year.notna()].copy()
    matched = matched.loc[rows.index]
    rows["fiscal_year"] = matched.year.astype(int)
    rows["fiscal_quarter"] = matched.quarter.astype(int)
    rows["start"] = pd.to_datetime(rows.start, errors="raise")
    rows["end"] = pd.to_datetime(rows.end, errors="raise")
    rows["filed"] = pd.to_datetime(rows.filed, utc=True, errors="raise")
    accepted = rows["accepted"] if "accepted" in rows else rows.filed
    rows["accepted"] = pd.to_datetime(accepted, utc=True, errors="coerce")
    rows["duration_days"] = (rows.end - rows.start).dt.days + 1
    valid_forms = ["10-Q", "10-K", "10-Q/A", "10-K/A"]
    rows = rows[rows.duration_days.between(70, 110) & rows.form.isin(valid_forms)]
    rows = rows.sort_values(["filed", "accn"]).drop_duplicates(
        ["fiscal_year", "fiscal_quarter"], keep="first"
    )
    normalized = pd.DataFrame({
        "ticker": ticker, "cik": cik, "concept": concept,
        "fiscal_year": rows.fiscal_year, "fiscal_quarter": rows.fiscal_quarter,
        "start": rows.start, "end": rows.end, "filed": rows.filed, "accepted": rows.accepted,
        "accession_number": rows.accn, "form_type": rows.form, "value": rows.val,
        "frame": rows.frame,
    })
    return normalized[columns].reset_index(drop=True)
