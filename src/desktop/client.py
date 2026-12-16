"""Клиент сервиса: все обращения к сети собраны здесь."""

import httpx


class ApiError(Exception):
    """Ошибка запроса с текстом для человека."""


class ApiClient:
    def __init__(self, base_url, timeout=10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            raise ApiError(f"Сервер {self.base_url} недоступен. Запустите сервис, см. README.")
        except httpx.TimeoutException:
            raise ApiError(f"Сервер {self.base_url} не ответил за {self.timeout:.0f} с")
        except httpx.HTTPError:
            raise ApiError(f"Не удалось обратиться по адресу {self.base_url}. Проверьте API_URL.")

        if response.status_code >= 400:
            detail = response.json().get("detail", "")
            if isinstance(detail, list):  # ошибки проверки полей
                names = [str(item["loc"][-1]) for item in detail]
                detail = "неверные поля: " + ", ".join(names)
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        return response.json()

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name):
        return self._request("GET", f"/groups/{name}/stats")

    def top_features(self, limit):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, fields):
        return self._request("POST", "/predict", json=fields)
