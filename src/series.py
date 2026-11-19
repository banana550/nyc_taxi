import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def build_series(df: pd.DataFrame, date_col: str, freq: str = "W") -> pd.Series:
    """Сбор временного ряда с заполнением пустых периодов нулями через resample."""
    counts = df.set_index(date_col).resample(freq).size()
    return counts.rename("records")


def smooth_series(
    series: pd.Series, window: int = 4, alpha: float = 0.3
) -> pd.DataFrame:
    """Расчет скользящего среднего, медианы и экспоненциального сглаживания."""
    return pd.DataFrame(
        {
            "series": series,
            "rolling_mean": series.rolling(window, center=True).mean(),
            "rolling_median": series.rolling(window, center=True).median(),
            "ewm": series.ewm(alpha=alpha).mean(),
        }
    )


def find_outliers_and_breaks(series: pd.Series, period: int = 52):
    """Декомпозиция ряда, поиск выбросов по остатку и точек перелома."""
    # Декомпозиция (если длина ряда позволяет)
    decomposition = seasonal_decompose(series, model="additive", period=period)
    resid = decomposition.resid.dropna()

    # Поиск выбросов по робастному стандартному отклонению (MAD * 1.4826)
    med_resid = resid.median()
    spread = 1.4826 * (resid - med_resid).abs().median()
    outliers = resid[(resid - med_resid).abs() > 3 * spread]

    return decomposition, outliers

## ---------------------------------------------------- ##
def build_group_series(
    df: pd.DataFrame,
    date_col: str,
    group_col: str,
    freq: str = "W",
    groups: list | None = None,
    value_col: str | None = None,
    agg: str = "median",
) -> pd.DataFrame:
    """Собирает временные ряды для выбранных групп (например, способ оплаты).
    Если value_col не задан — считает число записей за период."""
    temp = df[[date_col, group_col] + ([value_col] if value_col else [])].copy()
    temp[date_col] = pd.to_datetime(temp[date_col])
    temp[group_col] = temp[group_col].astype(str)

    if groups is not None:
        groups_str = [str(g) for g in groups]
        temp = temp[temp[group_col].isin(groups_str)]
    else:
        groups_str = sorted(temp[group_col].dropna().unique().tolist())

    temp = temp.set_index(date_col)
    series_dict = {}

    for grp in groups_str:
        sub = temp[temp[group_col] == grp]
        if value_col is None:
            s = sub.resample(freq).size()
        else:
            res = sub[value_col].resample(freq)
            if agg == "mean":
                s = res.mean()
            else:
                s = res.median()
        series_dict[grp] = s

    result = pd.DataFrame(series_dict).sort_index().fillna(0)
    return result


def normalize_to_index(group_df: pd.DataFrame, base_periods: int = 4) -> pd.DataFrame:
    """Приводит ряд каждой группы к индексу (начало = 100):
    (значение / среднее первых base_periods периодов) * 100."""
    idx_df = pd.DataFrame(index=group_df.index)
    for col in group_df.columns:
        s = group_df[col].astype("float64")
        base = s.iloc[:base_periods].mean()
        if base > 0:
            idx_df[col] = (s / base) * 100.0
        else:
            idx_df[col] = np.nan
    return idx_df


def naive_forecasts(series: pd.Series, h: int, season: int, k: int = 4) -> tuple[pd.Series, dict[str, np.ndarray]]:
    """Отрезает хвост длины h и считает три наивных прогноза:
    - last: последнее известное значение;
    - seasonal: значение того же периода один сезонный цикл назад;
    - mean_k: среднее за последние k периодов обучающей части."""
    if h <= 0 or h >= len(series):
        raise ValueError("Длина хвоста h должна быть больше 0 и меньше длины ряда.")

    train = series.iloc[:-h]
    tail = series.iloc[-h:]

    last_pred = np.repeat(float(train.iloc[-1]), h)

    if len(train) >= season:
        seasonal_vals = train.iloc[-season:].to_numpy(dtype="float64")
        if h <= season:
            seasonal_pred = seasonal_vals[:h]
        else:
            repeats = int(np.ceil(h / season))
            seasonal_pred = np.tile(seasonal_vals, repeats)[:h]
    else:
        seasonal_pred = np.repeat(float(train.iloc[-1]), h)

    k_eff = min(k, len(train))
    mean_k_pred = np.repeat(float(train.iloc[-k_eff:].mean()), h)

    preds = {
        "last": last_pred,
        "seasonal": seasonal_pred,
        "mean_k": mean_k_pred,
    }
    return tail, preds


def calc_mae(fact, pred) -> float:
    """Средняя абсолютная ошибка (MAE)."""
    fact_arr = np.asarray(fact, dtype="float64")
    pred_arr = np.asarray(pred, dtype="float64")
    return float(np.mean(np.abs(fact_arr - pred_arr)))


def calc_mape(fact, pred) -> float | None:
    """Средняя абсолютная процентная ошибка (MAPE, %).
    Возвращает None, если среди фактов есть нули (деление на ноль)."""
    fact_arr = np.asarray(fact, dtype="float64")
    pred_arr = np.asarray(pred, dtype="float64")
    if np.any(fact_arr == 0):
        return None
    return float(np.mean(np.abs((fact_arr - pred_arr) / fact_arr)) * 100.0)


def evaluate_naive_forecasts(series: pd.Series, h: int, season: int, k: int = 4) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Возвращает таблицу ошибок (Таблица 5), отложенный хвост и словарь прогнозов."""
    tail, preds = naive_forecasts(series, h=h, season=season, k=k)

    rule_names = [
        ("last", "Последнее значение"),
        ("seasonal", "Сезонный наивный прогноз"),
        ("mean_k", f"Среднее за {k} периодов"),
    ]

    rows = []
    for key, label in rule_names:
        y_pred = preds[key]
        mae_val = calc_mae(tail, y_pred)
        mape_val = calc_mape(tail, y_pred)
        mape_str = f"{mape_val:.2f}" if mape_val is not None else "Н/Д (есть 0)"
        rows.append({
            "Правило": label,
            "MAE": round(mae_val, 4),
            "MAPE, %": mape_str,
            "Комментарий": "",
        })

    rows.append({
        "Правило": "Длина хвоста h, периодов",
        "MAE": h,
        "MAPE, %": "-",
        "Комментарий": f"k={k}, season={season}",
    })

    return pd.DataFrame(rows), tail, preds