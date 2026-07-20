from __future__ import annotations

import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from src.phase2 import FAMILIES, universe
from src.pipeline import ROOT

FRESHNESS = datetime(2026, 7, 20, tzinfo=UTC)


class ApiModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class HealthResponse(ApiModel):
    status: Literal["ok"]
    data_freshness: datetime


class CompanySummary(ApiModel):
    ticker: str
    name: str
    sector: str
    mapping_confidence: str
    data_freshness: datetime


class CompanyDetail(CompanySummary):
    repository: str
    developer_first: bool
    limitations: list[str]


class RecordsResponse(ApiModel):
    ticker: str | None = None
    records: list[dict[str, Any]]
    data_freshness: datetime


class ResearchResponse(ApiModel):
    records: list[dict[str, Any]]
    data_freshness: datetime


app = FastAPI(title="Open-Source Earnings Research API", version="0.1.0",
              description="Point-in-time research evidence; no causal or investment claims.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
                   allow_credentials=False, allow_methods=["GET"], allow_headers=["Accept"])
_requests: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next: Any) -> Any:
    now = time.monotonic()
    client = request.client.host if request.client else "unknown"
    history = _requests[client]
    while history and history[0] < now - 60:
        history.popleft()
    if len(history) >= 120:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
    history.append(now)
    return await call_next(request)


def _company(ticker: str) -> dict[str, Any]:
    ticker = ticker.upper()
    match = next((company for company in universe() if company["ticker"] == ticker), None)
    if match is None:
        raise HTTPException(status_code=404, detail="ticker not found")
    return match


def _safe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.replace({float("nan"): None}).to_dict(orient="records")


def _panel() -> pd.DataFrame:
    path = ROOT / "data/processed/research_panel.parquet"
    if not path.exists():
        raise HTTPException(status_code=503, detail="research artifacts are not generated")
    return pd.read_parquet(path)


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    return FileResponse(ROOT / "dashboard/index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", data_freshness=FRESHNESS)


@app.get("/companies", response_model=list[CompanySummary])
def list_companies() -> list[CompanySummary]:
    return [CompanySummary(ticker=c["ticker"], name=c["name"], sector=c["sector"],
                           mapping_confidence=c["confidence"], data_freshness=FRESHNESS) for c in universe()]


@app.get("/companies/{ticker}", response_model=CompanyDetail)
def company_detail(ticker: str) -> CompanyDetail:
    c = _company(ticker)
    return CompanyDetail(ticker=c["ticker"], name=c["name"], sector=c["sector"],
                         mapping_confidence=c["confidence"], repository=c["repo"],
                         developer_first=c["developer_first"], data_freshness=FRESHNESS,
                         limitations=["Synthetic demonstration data", "Association is not causation",
                                      "Public activity may already be priced in"])


@app.get("/companies/{ticker}/timeline", response_model=RecordsResponse)
def company_timeline(ticker: str) -> RecordsResponse:
    c = _company(ticker)
    columns = ["fiscal_year", "fiscal_quarter", "announcement_timestamp", "prediction_cutoff_timestamp",
               "revenue_growth_yoy", "revenue_growth_acceleration", "opensource_equal_weight"]
    panel = _panel()
    frame = panel.loc[panel.ticker == c["ticker"], columns]
    return RecordsResponse(ticker=c["ticker"], records=_safe_records(frame), data_freshness=FRESHNESS)


@app.get("/companies/{ticker}/features", response_model=RecordsResponse)
def company_features(ticker: str) -> RecordsResponse:
    c = _company(ticker)
    columns = ["fiscal_year", "fiscal_quarter", "prediction_cutoff_timestamp"] + [
        f"{family}_equal_weight" for family in FAMILIES]
    panel = _panel()
    return RecordsResponse(ticker=c["ticker"], records=_safe_records(panel.loc[panel.ticker == c["ticker"], columns]),
                           data_freshness=FRESHNESS)


@app.get("/companies/{ticker}/predictions", response_model=RecordsResponse)
def company_predictions(ticker: str) -> RecordsResponse:
    c = _company(ticker)
    path = ROOT / "artifacts/phase_3/outputs/final_predictions.parquet"
    data = pd.read_parquet(path)
    return RecordsResponse(ticker=c["ticker"], records=_safe_records(data[data.ticker == c["ticker"]]),
                           data_freshness=FRESHNESS)


@app.get("/companies/{ticker}/evidence", response_model=RecordsResponse)
def company_evidence(ticker: str) -> RecordsResponse:
    c = _company(ticker)
    panel = _panel()
    frame = panel[panel.ticker == c["ticker"]].tail(8)
    records = [{"prediction_cutoff_timestamp": row.prediction_cutoff_timestamp,
                "source": "synthetic contract fixture", "repository": c["repo"],
                "observations": {"npm_growth": row.npm_growth,
                                 "external_contributor_share": row.external_contributor_share,
                                 "documentation_expansion": row.documentation_expansion}}
               for row in frame.itertuples()]
    return RecordsResponse(ticker=c["ticker"], records=records, data_freshness=FRESHNESS)


@app.get("/models/performance", response_model=ResearchResponse)
def model_performance() -> ResearchResponse:
    data = pd.read_csv(ROOT / "artifacts/phase_2/outputs/model_performance.csv")
    placebo = pd.read_csv(ROOT / "artifacts/phase_3/outputs/placebo_results.csv")
    records = _safe_records(data.assign(result_type="model")) + _safe_records(placebo.assign(result_type="placebo"))
    return ResearchResponse(records=records, data_freshness=FRESHNESS)


@app.get("/research/hypotheses", response_model=ResearchResponse)
def hypotheses() -> ResearchResponse:
    data = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
    return ResearchResponse(records=data, data_freshness=FRESHNESS)


@app.get("/research/limitations", response_model=ResearchResponse)
def limitations() -> ResearchResponse:
    records = [{"id": "synthetic", "text": "The public demo uses synthetic contract fixtures."},
               {"id": "attribution", "text": "Company-project attribution is imperfect."},
               {"id": "downloads", "text": "Bots and CI can contaminate package downloads."},
               {"id": "expectations", "text": "Free data omits historical analyst consensus."},
               {"id": "causality", "text": "Association is not causation."},
               {"id": "pricing", "text": "Public activity may already be priced in."}]
    return ResearchResponse(records=records, data_freshness=FRESHNESS)
