from fastapi.testclient import TestClient

from src.api import app


def test_ticker_cannot_be_used_for_path_access() -> None:
    client = TestClient(app)
    response = client.get("/companies/..%2F..%2F.env/features")
    assert response.status_code in {404, 422}
    assert ".env" not in response.text


def test_cors_is_restricted() -> None:
    response = TestClient(app).options("/health", headers={"Origin": "https://evil.example",
                                                           "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") is None

