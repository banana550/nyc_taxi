"""Маленькая витрина и модель для тестов: большой набор не нужен."""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import make_light_features  # noqa: E402


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n = 80
    distance = rng.uniform(0.5, 10, n)
    data = pd.DataFrame(
        {
            "pickup_datetime": pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 31 * 86400, n), unit="s"),
            "passenger_count": rng.integers(1, 5, n),
            "trip_distance": distance,
            "pickup_longitude": rng.uniform(-74.0, -73.95, n),
            "pickup_latitude": rng.uniform(40.73, 40.78, n),
            "dropoff_longitude": rng.uniform(-74.0, -73.95, n),
            "dropoff_latitude": rng.uniform(40.73, 40.78, n),
            "vendorid": rng.choice(["1", "2"], n),
            "fare_amount": 3 + 2.5 * distance,
            "target_card": rng.integers(0, 2, n),
        }
    )
    model = LinearRegression().fit(make_light_features(data), data["fare_amount"])

    features_file = tmp_path / "features.parquet"
    model_file = tmp_path / "model.joblib"
    importance_file = tmp_path / "importance.json"
    data.to_parquet(features_file)
    joblib.dump(model, model_file)
    importance_file.write_text(
        '[{"feature": "a", "importance": 1}, {"feature": "b", "importance": 0.9},'
        ' {"feature": "c", "importance": 0.8}, {"feature": "d", "importance": 0.7},'
        ' {"feature": "e", "importance": 0.6}, {"feature": "f", "importance": 0.5}]',
        encoding="utf-8",
    )

    # сервис читает пути из переменных окружения
    monkeypatch.setenv("FEATURES_PATH", str(features_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("IMPORTANCE_PATH", str(importance_file))
