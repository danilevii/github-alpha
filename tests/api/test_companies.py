from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_company_list_and_detail() -> None:
    response = client.get("/companies")
    assert response.status_code == 200 and len(response.json()) == 25
    detail = client.get("/companies/NET")
    assert detail.status_code == 200
    assert detail.json()["repository"] == "cloudflare/workerd"
    assert "data_freshness" in detail.json()


def test_unknown_company_is_404() -> None:
    assert client.get("/companies/NOPE").status_code == 404

