"""Модели Pydantic: форма запросов и ответов."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime


class PredictIn(BaseModel):
    """Исходные поля поездки."""

    model_config = ConfigDict(extra="forbid")  # лишние поля запрещены

    pickup_datetime: NaiveDatetime = Field(
        ge=datetime(2015, 1, 1),
        le=datetime(2015, 1, 31, 23, 59, 59),
        description="Время посадки (январь 2015)",
        examples=["2015-01-15T14:30:00"],
    )
    passenger_count: int = Field(ge=1, le=8, description="Число пассажиров", examples=[1])
    trip_distance: float = Field(gt=0, le=100, description="Расстояние, мили", examples=[2.5])
    pickup_longitude: float = Field(ge=-74.3, le=-73.7, description="Долгота посадки", examples=[-73.9855])
    pickup_latitude: float = Field(ge=40.5, le=41.0, description="Широта посадки", examples=[40.758])
    dropoff_longitude: float = Field(ge=-74.3, le=-73.7, description="Долгота высадки", examples=[-73.9772])
    dropoff_latitude: float = Field(ge=40.5, le=41.0, description="Широта высадки", examples=[40.7527])
    vendorid: int = Field(ge=1, le=2, description="Код перевозчика: 1 или 2", examples=[2])


class PredictOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: float = Field(description="Предсказанная стоимость поездки, $")
    model_version: str = Field(description="Версия модели")


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(description="Состояние сервиса")
    model_loaded: bool = Field(description="Загружена ли модель")
    rows: int = Field(description="Число строк витрины")
    model_version: str = Field(description="Версия модели")


class GroupStats(BaseModel):
    group: str = Field(description="Группа (способ оплаты)")
    count: int = Field(description="Число записей")
    median: float = Field(description="Медиана стоимости, $")
    mean: float = Field(description="Среднее стоимости, $")
    missing_share: float = Field(description="Доля пропусков")


class Feature(BaseModel):
    feature: str = Field(description="Название признака")
    importance: float = Field(description="Важность признака")
