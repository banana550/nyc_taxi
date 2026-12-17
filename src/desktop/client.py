"""Клиент сервиса: все обращения к сети собраны здесь."""

import httpx

# имена полей по-русски: для подписей в окне и для текста ошибок
FIELD_NAMES = {
    "pickup_datetime": "Время посадки",
    "passenger_count": "Пассажиров",
    "trip_distance": "Расстояние, мили",
    "pickup_longitude": "Долгота посадки",
    "pickup_latitude": "Широта посадки",
    "dropoff_longitude": "Долгота высадки",
    "dropoff_latitude": "Широта высадки",
    "vendorid": "Перевозчик (1 или 2)",
    "limit": "Сколько признаков",
}


class ApiError(Exception):
    """Ошибка запроса с текстом для человека."""


class ApiClient:
    def __init__(self, base_url, timeout=10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        url = self.base_url + path
        try:
            # trust_env=False: системный прокси не должен перехватывать локальный адрес
            response = httpx.request(
                method, url, timeout=self.timeout, trust_env=False, **kwargs
            )
        except httpx.ConnectError:
            raise ApiError(
                f"Сервер {self.base_url} недоступен. Запустите сервис, см. README."
            )
        except httpx.TimeoutException:
            raise ApiError(f"Сервер {self.base_url} не ответил за {self.timeout:.0f} с")
        except httpx.HTTPError:
            raise ApiError(
                f"Не удалось обратиться по адресу {self.base_url}. Проверьте API_URL."
            )

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                detail = "сервис вернул внутреннюю ошибку, см. терминал сервиса"
            if isinstance(detail, list):  # ошибки проверки полей
                names = []
                for item in detail:
                    name = str(item["loc"][-1])
                    names.append(FIELD_NAMES.get(name, name))
                detail = "неверные поля: " + ", ".join(names)
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError:
            raise ApiError(f"Адрес {self.base_url} ответил не JSON. Проверьте API_URL.")

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name):
        return self._request("GET", f"/groups/{name}/stats")

    def top_features(self, limit):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, fields):
        return self._request("POST", "/predict", json=fields)
