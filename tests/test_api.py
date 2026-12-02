"""API unit tests using FastAPI TestClient."""

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _valid_payload() -> dict:
    return {
        "students_registered": 650,
        "attendance_pct": 75.0,
        "menu_rating": 3.5,
        "temp_c": 28.0,
        "cooked_kg": 300.0,
        "plate_size_cm": 27.0,
        "meal": "lunch",
        "hostel": "Boys Hostel 1",
    }


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_payload() -> None:
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def test_predict_rejects_students_over_2500() -> None:
    payload = {**_valid_payload(), "students_registered": 2501}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_temp_below_4() -> None:
    payload = {**_valid_payload(), "temp_c": 3.9}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
