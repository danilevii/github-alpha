from fastapi.testclient import TestClient

from src.api import app


def test_all_research_endpoints_have_freshness() -> None:
    client = TestClient(app)
    for path in ["/companies/NET/timeline", "/companies/NET/features", "/companies/NET/evidence",
                 "/models/performance", "/research/hypotheses", "/research/limitations", "/health"]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert "data_freshness" in response.json(), path

