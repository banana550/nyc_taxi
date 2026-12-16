from fastapi.testclient import TestClient

from src.api.main import app

VALID = {
    "pickup_datetime": "2015-01-15T14:30:00",
    "passenger_count": 1,
    "trip_distance": 2.5,
    "pickup_longitude": -73.9855,
    "pickup_latitude": 40.758,
    "dropoff_longitude": -73.9772,
    "dropoff_latitude": 40.7527,
    "vendorid": 2,
}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/1/stats")
    assert response.status_code == 200
    assert "count" in response.json()
    assert "median" in response.json()
    assert "mean" in response.json()
    assert "missing_share" in response.json()


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/999/stats")
    assert response.status_code == 404


def test_top_limit(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top?limit=5")
    assert response.status_code == 200
    assert len(response.json()) == 5


def test_predict_ok(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        bad = {**VALID, "trip_distance": -5}
        response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_no_model(api_env, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "нет_такого_файла.joblib"))
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 503
