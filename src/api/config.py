"""Пути к файлам. Берутся из переменных окружения, иначе значения по умолчанию."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def features_path():
    return os.getenv("FEATURES_PATH", os.path.join(ROOT, "data", "processed", "features.parquet"))


def model_path():
    return os.getenv("MODEL_PATH", os.path.join(ROOT, "models", "regressor_light.joblib"))


def importance_path():
    return os.getenv("IMPORTANCE_PATH", os.path.join(ROOT, "models", "importance.json"))
