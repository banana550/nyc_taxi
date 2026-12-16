"""Часть 5: регрессия и классификация."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import CATEGORICAL, FEATURES_PATH, META, ROOT

SEED = 42
MODELS_DIR = ROOT / "models"
TARGETS = {"Регрессия": "fare_amount", "Классификация": "target_card"}


def load_split(path: Path = FEATURES_PATH, test_share: float = 0.2):
    """Разбиение по времени: в тест уходят последние 20 % записей."""
    data = pd.read_parquet(path).sort_values("pickup_datetime").reset_index(drop=True)
    cols = [c for c in data.columns if c not in META]
    for c in cols:
        if c not in CATEGORICAL:
            data[c] = data[c].astype("float32")
    cut = int(len(data) * (1 - test_share))
    return data.iloc[:cut], data.iloc[cut:], cols


def make_pipeline(model, cols) -> Pipeline:
    category = [c for c in cols if c in CATEGORICAL]
    numeric = [c for c in cols if c not in CATEGORICAL]
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])


def candidates(task: str) -> dict:
    if task == "Регрессия":
        return {
            "Baseline": DummyRegressor(strategy="median"),
            "Линейная": Ridge(),
            "Деревья": HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED),
        }
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Линейная": LogisticRegression(max_iter=1000),
        "Деревья": HistGradientBoostingClassifier(learning_rate=0.05, random_state=SEED),
    }


def run_task(task: str, train: pd.DataFrame, test: pd.DataFrame, cols: list):
    """Кросс-валидация на обучающей части и оценка на тесте. Лучшая модель выбирается по CV."""
    target = TARGETS[task]
    regression = task == "Регрессия"
    scoring = "neg_mean_absolute_error" if regression else "f1_macro"
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, extra, fitted, cv_means = [], [], {}, {}
    for name, model in candidates(task).items():
        pipe = make_pipeline(model, cols)
        scores = cross_val_score(pipe, train[cols], train[target], cv=cv, scoring=scoring)
        if regression:
            scores = -scores
        pipe.fit(train[cols], train[target])
        pred = pipe.predict(test[cols])
        fact = test[target]
        if regression:
            value = mean_absolute_error(fact, pred)
            extra.append((name, value, np.sqrt(mean_squared_error(fact, pred)), r2_score(fact, pred)))
        else:
            value = f1_score(fact, pred, average="macro")
            extra.append((name, value, float((pred == fact).mean())))
        rows.append((task, name, f"{scores.mean():.4f} ± {scores.std():.4f}", round(float(value), 4)))
        fitted[name] = pipe
        cv_means[name] = scores.mean()
    pick = min if regression else max
    best = pick(["Линейная", "Деревья"], key=cv_means.get)
    table = pd.DataFrame(rows, columns=["Задача", "Модель", "Кросс-валидация, среднее ± разброс", "Тест"])
    names = ["Модель", "MAE", "RMSE", "R²"] if regression else ["Модель", "F1 macro", "accuracy"]
    return table, pd.DataFrame(extra, columns=names), fitted[best], best


def tree_depth_curve(train, test, cols, depths=(1, 2, 4, 8, 16, None)) -> pd.DataFrame:
    """Таблица 11: переобучение дерева регрессии (MAE)."""
    rows = []
    for depth in depths:
        pipe = make_pipeline(DecisionTreeRegressor(max_depth=depth, random_state=SEED), cols)
        pipe.fit(train[cols], train["fare_amount"])
        rows.append(
            (
                "без ограничения" if depth is None else str(depth),
                mean_absolute_error(train["fare_amount"], pipe.predict(train[cols])),
                mean_absolute_error(test["fare_amount"], pipe.predict(test[cols])),
            )
        )
    return pd.DataFrame(rows, columns=["Глубина дерева", "Обучающая часть", "Тестовая часть"])


def top_importance(model, task, test, cols, n_rows: int = 10_000) -> list[dict]:
    part = test.sample(min(n_rows, len(test)), random_state=SEED)
    scoring = "neg_mean_absolute_error" if task == "Регрессия" else "f1_macro"
    result = permutation_importance(
        model, part[cols], part[TARGETS[task]], n_repeats=5, random_state=SEED, scoring=scoring
    )
    top = sorted(zip(cols, result.importances_mean), key=lambda p: p[1], reverse=True)[:10]
    return [{"feature": n, "importance": float(v)} for n, v in top]


def save_all(regressor, classifier, reg_top, clf_top, path: Path = MODELS_DIR) -> None:
    path.mkdir(exist_ok=True)
    joblib.dump(regressor, path / "regressor.joblib", compress=3)
    joblib.dump(classifier, path / "classifier.joblib", compress=3)
    for name, rows in (("importance.json", reg_top), ("importance_classifier.json", clf_top)):
        (path / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    train, test, cols = load_split()
    best, tops = {}, {}
    for task in TARGETS:
        table, _, model, name = run_task(task, train, test, cols)
        print(table.to_string(index=False), f"\nЛучшая: {name}\n")
        best[task] = model
        tops[task] = top_importance(model, task, test, cols)
    save_all(best["Регрессия"], best["Классификация"], tops["Регрессия"], tops["Классификация"])
    print(f"Сохранено в {MODELS_DIR}")


if __name__ == "__main__":
    main()
