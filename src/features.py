"""Часть 3: текст и витрина признаков. Запуск: python -m src.features"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "clean.parquet"
FEATURES_PATH = ROOT / "data" / "processed" / "features.parquet"
DOC_PATH = ROOT / "FEATURES.md"

SAMPLE_SIZE = 200_000
SEED = 42

# Служебные колонки: ключ, цели, дата для разбиения и исходный текст
META = ["record_id", "fare_amount", "target_card", "pickup_datetime", "text"]
CATEGORICAL = ["vendorid", "ratecodeid", "day_part"]

NEEDED = [
    "vendorid", "tpep_pickup_datetime", "passenger_count", "trip_distance",
    "pickup_longitude", "pickup_latitude", "ratecodeid", "store_and_fwd_flag",
    "dropoff_longitude", "dropoff_latitude", "payment_type", "fare_amount", "extra",
]

# ---------------------------------------------------------------- текст
VENDORS = {"1": "Creative Mobile Technologies", "2": "VeriFone"}
RATES = {
    "1": "стандартный тариф", "2": "тариф аэропорт JFK", "3": "тариф Ньюарк",
    "4": "тариф Нассау Уэстчестер", "5": "договорной тариф", "6": "групповой тариф",
}
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]

TOKEN = re.compile(r"[а-яa-z]+")
STOP = {"для", "при", "это", "или", "как", "что", "the"}

# сущности предметной области
RE_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")
RE_MILES = re.compile(r"\d+(?:\.\d+)?\s?мил[ьия]")
RE_PASSENGERS = re.compile(r"\d+\s?пассажир\w*")
RE_AIRPORT = re.compile(r"JFK|Ньюарк|аэропорт", re.I)


def tokens(text: str) -> list[str]:
    words = TOKEN.findall(text.lower().replace("ё", "е"))
    return [w for w in words if w not in STOP and len(w) > 2]


def make_description(row) -> str:
    """Служебное описание поездки из кодов и полей записи.

    В наборе такси нет свободного текста, поэтому он собирается по словарю
    данных TLC. Стоимость, чаевые и способ оплаты в текст НЕ входят (утечка).
    """
    n = int(row.passenger_count)
    parts = [
        f"Перевозчик {VENDORS.get(row.vendorid, 'неизвестен')}",
        RATES.get(row.ratecodeid, "тариф не указан"),
        f"{WEEKDAYS[row.day_of_week]}, {row.day_part}, посадка в {row.hour}:00",
        "выходной день" if row.is_weekend else "будний день",
        f"{n} пассажир(ов)",
        "поездка группой" if n > 1 else "одиночная поездка",
        f"расстояние {row.trip_distance:.1f} миль",
    ]
    if row.trip_distance > 5:
        parts.append("дальняя поездка")
    elif row.trip_distance < 1:
        parts.append("короткая поездка")
    if not row.is_weekend and row.hour in (7, 8, 9, 16, 17, 18, 19):
        parts.append("час пик")
    return ". ".join(parts) + "."


def word_frequencies(texts, top: int = 30):
    """Частотный словарь и список биграмм."""
    freq, pairs = Counter(), Counter()
    for text in texts:
        words = tokens(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    words_df = pd.DataFrame(freq.most_common(top), columns=["Слово", "Частота"])
    bi_df = pd.DataFrame(
        [(" ".join(p), c) for p, c in pairs.most_common(top)],
        columns=["Биграмма", "Частота биграммы"],
    )
    table = pd.concat([words_df, bi_df], axis=1)
    table.index = range(1, len(table) + 1)
    return table


def word_share_by_period(df: pd.DataFrame, words: list[str], freq: str = "W") -> pd.DataFrame:
    """Доля записей периода, в которых встречается слово."""
    token_sets = df["text"].map(lambda t: set(tokens(t)))
    flags = pd.DataFrame(
        {w: token_sets.map(lambda s, w=w: w in s) for w in words}, index=df.index
    )
    flags["date"] = df["pickup_datetime"]
    return flags.set_index("date").resample(freq).mean()


def tfidf_by_group(texts: pd.Series, groups: pd.Series, top: int = 5) -> pd.DataFrame:
    """Слова, средний TF-IDF которых в группе сильнее всего выше среднего по набору."""
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False)
    matrix = vec.fit_transform(texts)
    names = vec.get_feature_names_out()
    overall = np.asarray(matrix.mean(axis=0)).ravel()
    rows = []
    for group in sorted(groups.unique()):
        inside = np.asarray(matrix[(groups == group).to_numpy()].mean(axis=0)).ravel()
        diff = inside - overall
        for i in np.argsort(diff)[::-1][:top]:
            rows.append((group, names[i], inside[i], diff[i]))
    return pd.DataFrame(rows, columns=["Группа", "Слово", "Средний TF-IDF", "Превышение над набором"])


# ---------------------------------------------------------------- признаки
def load_clean(path: Path = CLEAN_PATH) -> pd.DataFrame:
    """Читает только нужные колонки (экономия памяти), имена приводит к нижнему регистру."""
    names = pq.read_schema(path).names
    cols = [c for c in names if c.lower() in NEEDED]
    df = pd.read_parquet(path, columns=cols)
    df.columns = df.columns.str.lower()
    missing = set(NEEDED) - set(df.columns)
    if missing:
        raise KeyError(f"В clean.parquet нет колонок: {sorted(missing)}")
    return df


def _code(series: pd.Series) -> pd.Series:
    """Код категории строкой без '.0'."""
    return series.astype(str).str.replace(r"\.0$", "", regex=True).astype("category")


def _zone(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Ячейка сетки ~1 км."""
    return (lat.astype("float64") * 100).round().astype("int64") * 100_000 + (
        lon.astype("float64") * 100
    ).round().astype("int64")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Предметные ограничения, которых не хватило для моделирования."""
    df["record_id"] = np.arange(len(df), dtype="int64")
    ok = (
        (df["trip_distance"] > 0)
        & (df["trip_distance"] <= 100)
        & (df["fare_amount"] > 0)
        & df["passenger_count"].between(1, 8)
    )
    for side in ("pickup", "dropoff"):
        ok &= df[f"{side}_longitude"].between(-74.3, -73.7)
        ok &= df[f"{side}_latitude"].between(40.5, 41.0)
    df = df.loc[ok].copy()
    df["payment_type"] = _code(df["payment_type"])
    # только карта и наличные: остальные способы — доли процента
    return df.loc[df["payment_type"].isin(["1", "2"])].copy()


def build_features(df: pd.DataFrame, sample_size: int = SAMPLE_SIZE) -> pd.DataFrame:
    df = prepare(df)
    when = pd.to_datetime(df["tpep_pickup_datetime"])
    df["pickup_datetime"] = when
    df["month"] = when.dt.month.astype("int8")
    df["day"] = when.dt.day.astype("int8")
    df["hour"] = when.dt.hour.astype("int8")
    df["day_of_week"] = when.dt.dayofweek.astype("int8")
    df["is_weekend"] = df["day_of_week"] >= 5
    df["days_from_start"] = (when.dt.normalize() - when.min().normalize()).dt.days.astype("int16")
    df["is_storm"] = when.dt.day.isin([26, 27]) & (when.dt.month == 1)

    # агрегаты по группам (без целевой переменной) — по всему набору
    pu = _zone(df["pickup_latitude"], df["pickup_longitude"])
    do = _zone(df["dropoff_latitude"], df["dropoff_longitude"])
    for name, key in (("pickup", pu), ("dropoff", do)):
        df[f"{name}_zone_freq"] = key.map(key.value_counts(normalize=True)).astype("float32")
        median = df.groupby(key)["trip_distance"].transform("median")
        df[f"{name}_zone_median_dist"] = median.astype("float32")
    df["route_freq"] = (
        df.groupby([pu, do])["trip_distance"].transform("size") / len(df)
    ).astype("float32")
    slot = df.groupby(["day_of_week", "hour"])["trip_distance"]
    df["hour_dow_trips"] = slot.transform("size").astype("int32")
    df["hour_dow_median_dist"] = slot.transform("median").astype("float32")
    df["dist_dev_pickup_zone"] = (df["trip_distance"] - df["pickup_zone_median_dist"]).astype("float32")

    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=SEED)
    df = df.sort_values("pickup_datetime").reset_index(drop=True)

    df["target_card"] = (df["payment_type"] == "1").astype("int8")
    df["vendorid"] = _code(df["vendorid"]).astype(str)
    df["ratecodeid"] = _code(df["ratecodeid"]).astype(str)
    df["store_and_fwd"] = df["store_and_fwd_flag"].astype(str).str.upper().isin(["Y", "TRUE", "1"])
    df["day_part"] = pd.cut(
        df["hour"], bins=[-1, 5, 11, 17, 23], labels=["ночь", "утро", "день", "вечер"]
    ).astype(str)
    df["delta_lat"] = (df["dropoff_latitude"] - df["pickup_latitude"]).abs().astype("float32")
    df["delta_lon"] = (df["dropoff_longitude"] - df["pickup_longitude"]).abs().astype("float32")

    df["text"] = [make_description(r) for r in df.itertuples(index=False)]
    words = df["text"].map(tokens)
    df["text_len"] = df["text"].str.len().astype("int32")
    df["word_count"] = words.map(len).astype("int16")
    df["n_entities"] = sum(
        df["text"].str.count(p.pattern, flags=p.flags) for p in (RE_TIME, RE_MILES, RE_PASSENGERS, RE_AIRPORT)
    ).astype("int8")
    df["has_airport"] = df["text"].str.contains(RE_AIRPORT)
    df["has_long"] = df["text"].str.contains("дальняя", regex=False)
    df["has_short"] = df["text"].str.contains("короткая", regex=False)
    df["has_group"] = df["text"].str.contains("группой", regex=False)
    df["has_rush"] = df["text"].str.contains("час пик", regex=False)
    return df[META + list(DESCRIPTIONS)]


# имя: (источник, способ расчёта)
DESCRIPTIONS = {
    "trip_distance": ("Исходные числовые", "расстояние, мили (в сервисе — оценка по маршруту)"),
    "passenger_count": ("Исходные числовые", "число пассажиров"),
    "pickup_longitude": ("Исходные числовые", "долгота посадки"),
    "pickup_latitude": ("Исходные числовые", "широта посадки"),
    "dropoff_longitude": ("Исходные числовые", "долгота высадки"),
    "dropoff_latitude": ("Исходные числовые", "широта высадки"),
    "extra": ("Исходные числовые", "надбавка за ночь / час пик"),
    "delta_lat": ("Исходные числовые", "|широта высадки − широта посадки|"),
    "delta_lon": ("Исходные числовые", "|долгота высадки − долгота посадки|"),
    "vendorid": ("Категории", "код перевозчика (one-hot в Pipeline)"),
    "ratecodeid": ("Категории", "код тарифа (one-hot в Pipeline)"),
    "store_and_fwd": ("Категории", "запись хранилась в машине до отправки"),
    "day_part": ("Категории", "время суток (one-hot в Pipeline)"),
    "pickup_zone_freq": ("Категории", "доля поездок из ячейки посадки ~1 км"),
    "dropoff_zone_freq": ("Категории", "доля поездок в ячейку высадки"),
    "route_freq": ("Категории", "доля поездок по паре ячеек"),
    "month": ("Дата", "месяц"),
    "day": ("Дата", "день месяца"),
    "hour": ("Дата", "час посадки"),
    "day_of_week": ("Дата", "день недели, 0 = понедельник"),
    "is_weekend": ("Дата", "суббота или воскресенье"),
    "days_from_start": ("Дата", "дней от начала наблюдений"),
    "is_storm": ("Дата", "26–27 января (метель)"),
    "pickup_zone_median_dist": ("Агрегаты по группе", "медиана расстояния в ячейке посадки"),
    "dropoff_zone_median_dist": ("Агрегаты по группе", "медиана расстояния в ячейке высадки"),
    "hour_dow_trips": ("Агрегаты по группе", "число поездок в этот час и день недели"),
    "hour_dow_median_dist": ("Агрегаты по группе", "медиана расстояния в этот час и день недели"),
    "dist_dev_pickup_zone": ("Агрегаты по группе", "расстояние минус медиана ячейки посадки"),
    "text_len": ("Текст", "символов в описании"),
    "word_count": ("Текст", "токенов в описании"),
    "n_entities": ("Текст", "число сущностей (время, мили, пассажиры, аэропорт)"),
    "has_airport": ("Текст", "найден аэропорт"),
    "has_long": ("Текст", "есть «дальняя»"),
    "has_short": ("Текст", "есть «короткая»"),
    "has_group": ("Текст", "есть «группой»"),
    "has_rush": ("Текст", "есть «час пик»"),
}


def select_features(df: pd.DataFrame):
    """Убирает почти постоянные (>95 %) и сильно коррелирующие (|r|>0.9) колонки."""
    dropped = {}
    kept = []
    for col in [c for c in df.columns if c not in META]:
        share = df[col].value_counts(normalize=True, dropna=False).iloc[0]
        if share > 0.95:
            dropped[col] = f"почти постоянный: одно значение в {share:.1%} строк"
        else:
            kept.append(col)

    numeric = [c for c in kept if c not in CATEGORICAL]
    corr = df[numeric].astype("float32").corr().abs()
    accepted = []
    for col in numeric:
        twin = next((a for a in accepted if corr.loc[a, col] > 0.9), None)
        if twin:
            dropped[col] = f"повторяет {twin}: |r| = {corr.loc[twin, col]:.3f}"
            kept.remove(col)
        else:
            accepted.append(col)
    return df[META + kept], dropped


def composition_table(features: pd.DataFrame, dropped: dict) -> pd.DataFrame:
    """Таблица 7."""
    rows = []
    for source in ["Категории", "Дата", "Агрегаты по группе", "Текст", "Исходные числовые"]:
        kept = [c for c, v in DESCRIPTIONS.items() if v[0] == source and c in features]
        out = [c for c in dropped if DESCRIPTIONS[c][0] == source]
        rows.append((source, len(kept), ", ".join(kept[:3]), ", ".join(out) or "—"))
    total = sum(r[1] for r in rows)
    rows.append(("Итого", total, "", str(len(dropped))))
    return pd.DataFrame(rows, columns=["Источник", "Колонок", "Примеры", "Отброшено при отборе"])


def write_doc(features: pd.DataFrame, dropped: dict, path: Path = DOC_PATH) -> None:
    lines = [
        "# Витрина признаков (data/processed/features.parquet)",
        "",
        f"Строк: {len(features):,}. Случайная выборка (random_state={SEED}) поездок с оплатой "
        "картой или наличными после фильтров расстояния (0–100 миль) и координат Нью-Йорка.",
        "Агрегаты и частоты посчитаны по всему отфильтрованному набору, цель в них не участвует.",
        "Свободного текста в наборе нет: `text` собран из кодов записи по шаблону, "
        "без стоимости, чаевых и способа оплаты.",
        "",
        "| Колонка | Тип | Источник | Как получена | Модель |",
        "|---|---|---|---|---|",
        f"| record_id | {features['record_id'].dtype} | ключ | номер строки clean.parquet | нет |",
        f"| fare_amount | {features['fare_amount'].dtype} | цель | стоимость по счётчику | цель регрессии |",
        "| target_card | int8 | цель | 1 — карта, 0 — наличные | цель классификации |",
        "| pickup_datetime | datetime | служебная | для разбиения по времени | нет |",
        "| text | str | служебная | описание поездки по шаблону | нет |",
    ]
    for col in features.columns:
        if col not in META:
            source, how = DESCRIPTIONS[col]
            lines.append(f"| {col} | {features[col].dtype} | {source} | {how} | да |")
    lines += ["", "## Отброшены при отборе", ""]
    lines += [f"- `{c}` — {why}" for c, why in dropped.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_features():
    features, dropped = select_features(build_features(load_clean()))
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)
    write_doc(features, dropped)
    return features, dropped


if __name__ == "__main__":
    data, removed = make_features()
    print(f"Витрина: {len(data):,} строк, {data.shape[1] - len(META)} признаков")
    print(composition_table(data, removed).to_string(index=False))


# ---------------------------------------------------------------- ЛР4: признаки для сервиса
# Облегчённая модель обучается на тех полях, которые человек вводит в окне.
LIGHT_COLUMNS = [
    "passenger_count", "trip_distance",
    "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude",
    "vendorid", "hour", "day_of_week",
]


def make_light_features(df):
    """Из исходных полей поездки делает таблицу признаков облегчённой модели.

    Эту функцию вызывают и обучение (src/train_light.py), и сервис.
    В таблице df нужны колонки: passenger_count, trip_distance, четыре координаты,
    vendorid и pickup_datetime (тип datetime).
    """
    result = df[LIGHT_COLUMNS[:6]].copy()
    result["vendorid"] = df["vendorid"].astype(int)
    result["hour"] = df["pickup_datetime"].dt.hour
    result["day_of_week"] = df["pickup_datetime"].dt.dayofweek
    return result
