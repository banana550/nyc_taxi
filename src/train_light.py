"""Обучение облегчённой модели для сервиса. Запуск: python -m src.train_light"""

import os

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.features import make_light_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(ROOT, "data", "processed", "features.parquet")
MODEL_PATH = os.path.join(ROOT, "models", "regressor_light.joblib")


def main():
    data = pd.read_parquet(FEATURES_PATH)
    data = data.sort_values("pickup_datetime")
    x = make_light_features(data)
    y = data["fare_amount"]

    # как в работе 3: последние 20 % записей по времени идут в тест
    cut = int(len(data) * 0.8)
    x_train, x_test = x.iloc[:cut], x.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    model = RandomForestRegressor(
        n_estimators=50, max_depth=12, min_samples_leaf=20, random_state=42, n_jobs=-1
    )
    model.fit(x_train, y_train)

    mae_base = mean_absolute_error(y_test, baseline.predict(x_test))
    mae_model = mean_absolute_error(y_test, model.predict(x_test))
    print(f"MAE baseline: {mae_base:.3f}")
    print(f"MAE облегчённой модели: {mae_model:.3f}")
    print(f"MAE меньше baseline на {(1 - mae_model / mae_base) * 100:.1f} %")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print("Сохранено:", MODEL_PATH)


if __name__ == "__main__":
    main()
