from fastapi.testclient import TestClient

from src.api import app


def test_predictions_include_cutoff_and_errors() -> None:
    response = TestClient(app).get("/companies/NET/predictions")
    assert response.status_code == 200
    record = response.json()["records"][0]
    assert "prediction_cutoff_timestamp" in record
    assert "error" in record

