from pathlib import Path

import httpx

from src.ingestion.market import CallRateLimiter, MassiveClient


def test_massive_uses_bearer_header_and_adjusted_bars(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "OK", "request_id": "r1", "results": [
            {"t": 1704153600000, "c": 10.5, "o": 10, "h": 11, "l": 9.5, "v": 1000}]})
    client = MassiveClient(tmp_path, "secret", httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.daily_bars("NET", "2024-01-01", "2024-01-31")
    assert len(result) == 1 and result.iloc[0].adjusted_close == 10.5
    assert requests[0].headers["authorization"] == "Bearer secret"
    assert requests[0].url.params["adjusted"] == "true"
    assert "secret" not in requests[0].url.query.decode()


def test_two_calls_per_minute_rate_limit() -> None:
    now = [0.0]
    sleeps: list[float] = []
    def clock() -> float:
        return now[0]
    def sleeper(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds
    limiter = CallRateLimiter(calls=2, period_seconds=60, clock=clock, sleeper=sleeper)
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    assert len(sleeps) == 1 and sleeps[0] >= 60
