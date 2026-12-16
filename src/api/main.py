"""Приложение FastAPI. Маршрут принимает запрос и возвращает ответ, расчёты — в service.py."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api import service
from src.api.schemas import Feature, GroupStats, Health, PredictIn, PredictOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(app):
    service.load()  # один раз при старте
    yield


app = FastAPI(
    title="Сервис поездок NYC Taxi",
    description="Статистика по способу оплаты, важность признаков и прогноз стоимости поездки "
    "жёлтого такси Нью-Йорка (январь 2015).",
    version="1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def write_log(request: Request, call_next):
    """В журнал попадают метод, путь, код ответа и время. Тело запроса не пишется."""
    start = time.time()
    response = await call_next(request)
    milliseconds = (time.time() - start) * 1000
    logging.info("%s %s %s %.0f мс", request.method, request.url.path, response.status_code, milliseconds)
    return response


@app.get(
    "/health",
    response_model=Health,
    summary="Состояние сервиса",
    description="Показывает, что сервис работает, загружена ли модель и сколько строк в витрине.",
)
def health():
    return service.health()


@app.get(
    "/groups/{name}/stats",
    response_model=GroupStats,
    summary="Статистика по группе",
    description="Группа — способ оплаты: 1 (карта) или 2 (наличные). "
    "Возвращает число записей, медиану и среднее стоимости, долю пропусков.",
    responses={404: {"description": "Группа не найдена"}, 503: {"description": "Витрина не загружена"}},
)
def group_stats(name: str):
    if not service.data_ready():
        raise HTTPException(503, "Витрина не загружена, см. README, раздел «Данные»")
    result = service.group_stats(name)
    if result is None:
        raise HTTPException(404, f"Группа «{name}» не найдена. Есть: 1 (карта), 2 (наличные)")
    return result


@app.get(
    "/features/top",
    response_model=list[Feature],
    summary="Самые важные признаки",
    description="Первые limit признаков из файла models/importance.json.",
)
def features_top(limit: int = Query(10, ge=1, le=50, description="Сколько признаков вернуть")):
    return service.top_features(limit)


@app.post(
    "/predict",
    response_model=PredictOut,
    summary="Предсказание стоимости поездки",
    description="По исходным полям поездки возвращает предсказанную стоимость в долларах.",
    responses={503: {"description": "Модель не загружена"}},
)
def predict(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(503, "Модель не загружена, см. README, раздел «Данные»")
    return service.predict(item)
