# NYC Taxi: сервис прогноза стоимости поездки и клиентское окно

Система прогнозирует стоимость поездки жёлтого такси Нью-Йорка (`fare_amount`, январь 2015).
Сервис на FastAPI загружает модель и витрину из работы 3 и отдаёт состояние, статистику по
способу оплаты, топ признаков и прогноз. Окно на Tkinter показывает ответы сервиса.

![Окно приложения](docs/window.png)

## Модель

В сервисе работает регрессия: у неё выигрыш над baseline больше, чем у классификации.
Работает облегчённая модель на 8 полях запроса (случайный лес), её метрика записана рядом с полной.

| Задача | Метрика | Baseline | Полная модель (работа 3) | Облегчённая модель (сервис) |
|---|---|---|---|---|
| Регрессия | MAE, $ | 3.537 | 110597.4286 | 1.007 |
| Классификация | F1 macro | 0.388 | 0.509 | не используется |

## Требования

- Python 3.12.14
- poetry (`pip install poetry`)
- Linux: пакет `python3-tk` (`sudo apt install python3-tk`)

Команды выполняются в Windows PowerShell из папки проекта.

## Установка

```powershell
git clone <ССЫЛКА_НА_РЕПОЗИТОРИЙ> nyc_taxi
cd nyc_taxi
poetry config virtualenvs.in-project true
poetry env use py -3.12
poetry install
```

## Данные

Данные и модели в репозиторий не входят. Скачайте `yellow_tripdata_2015-01.csv`
(источник указан в `docs/DATASET.md`) и положите в `data/raw/`. Затем:

```powershell
poetry run python -m src.pipeline --input data/raw/yellow_tripdata_2015-01.csv --output data/processed/clean.parquet
poetry run python -m src.features
poetry run python -m src.models
poetry run python -m src.train_light
```

Появятся `data/processed/clean.parquet`, `data/processed/features.parquet`, папка `models/`
и файл облегчённой модели `models/regressor_light.joblib`.

## Запуск сервиса

```powershell
poetry run uvicorn src.api.main:app
```

Страница с описанием методов (на русском): http://127.0.0.1:8000/docs. Окно с сервисом не закрывайте.

## Запуск окна

Во втором терминале:

```powershell
cd nyc_taxi
poetry run python -m src.desktop.app
```

Другой адрес сервиса: `$env:API_URL = "http://127.0.0.1:8001"` перед запуском окна.

## Тесты

```powershell
poetry run pytest -q
```

Тестам не нужны большой набор и запущенный сервис.

## Частые ошибки

| Что видно | Причина | Что делать |
|---|---|---|
| `address already in use`, `WinError 10048` | порт 8000 занят | `poetry run uvicorn src.api.main:app --port 8001` и `$env:API_URL = "http://127.0.0.1:8001"` |
| «Модель не загружена» | нет `models/regressor_light.joblib` или `features.parquet` | выполнить раздел «Данные», перезапустить сервис |
| «Сервер … недоступен» | сервис не запущен или неверный `API_URL` | запустить сервис, проверить `$env:API_URL` |
| `ModuleNotFoundError: No module named 'src'` | файл запущен напрямую | запускать из корня проекта с `-m` |
| Окно не открывается | нет Tk | проверить `poetry run python -m tkinter` |
