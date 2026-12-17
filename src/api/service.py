"""Расчёты сервиса. Здесь нет ничего про HTTP, поэтому функции можно вызвать как обычные."""

import json
import logging
import os

import joblib
import pandas as pd

from src.api import config
from src.features import make_light_features

MODEL_VERSION = "light-1"

# значение столбца группы (payment_type из работы 2) -> значение target_card в витрине
GROUPS = {"1": 1, "2": 0}

model = None
data = None
importance = []


def load():
    """Читает модель, витрину и важность признаков. Если файла нет, сервис всё равно стартует."""
    global model, data, importance

    if os.path.exists(config.model_path()):
        model = joblib.load(config.model_path())
    else:
        model = None
        logging.warning("Файл модели не найден: %s", config.model_path())  # noqa: LOG015

    if os.path.exists(config.features_path()):
        data = pd.read_parquet(config.features_path())
    else:
        data = None
        logging.warning("Файл витрины не найден: %s", config.features_path())  # noqa: LOG015

    if os.path.exists(config.importance_path()):
        with open(config.importance_path(), encoding="utf-8") as file:
            importance = json.load(file)
    else:
        importance = []
        logging.warning("Файл важности не найден: %s", config.importance_path())  # noqa: LOG015


def model_ready():
    return model is not None


def data_ready():
    return data is not None


def health():
    rows = 0
    if data is not None:
        rows = len(data)
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "rows": rows,
        "model_version": MODEL_VERSION,
    }


def group_stats(name):
    """Статистика по группе. Если такой группы нет, возвращает None."""
    if name not in GROUPS:
        return None
    fares = data[data["target_card"] == GROUPS[name]]["fare_amount"]
    if fares.empty:  # в витрине нет поездок этой группы
        return None
    return {
        "group": name,
        "count": len(fares),
        "median": float(fares.median()),
        "mean": float(fares.mean()),
        "missing_share": float(fares.isna().mean()),
    }


def top_features(limit):
    return importance[:limit]


def predict(item):
    """item — запрос PredictIn. Возвращает предсказанную стоимость."""
    row = pd.DataFrame([item.model_dump()])
    row["pickup_datetime"] = pd.to_datetime(row["pickup_datetime"])
    features = make_light_features(row)
    prediction = model.predict(features)[0]
    return {"prediction": float(prediction), "model_version": MODEL_VERSION}
