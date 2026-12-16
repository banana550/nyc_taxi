import json

import httpx

body = {
    "pickup_datetime": "2015-01-15T14:30:00",
    "passenger_count": 1,
    "trip_distance": 2.5,
    "pickup_longitude": -73.9855,
    "pickup_latitude": 40.758,
    "dropoff_longitude": -73.9772,
    "dropoff_latitude": 40.7527,
    "vendorid": "2",
}
requests = [
    ("GET /health", "GET", "/health", None),
    ("GET /groups/1/stats", "GET", "/groups/1/stats", None),
    ("GET /groups/999/stats", "GET", "/groups/999/stats", None),
    ("GET /features/top?limit=5", "GET", "/features/top?limit=5", None),
    ("POST /predict, верное тело", "POST", "/predict", body),
    ("POST /predict, отрицательное число", "POST", "/predict", {**body, "trip_distance": -5}),
    ("POST /predict, лишнее поле", "POST", "/predict", {**body, "tip": 1}),
]

with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=30) as client:
    print("| Запрос | Код | Фрагмент ответа |")
    print("|---|---|---|")
    for title, method, path, data in requests:
        response = client.request(method, path, json=data)
        text = json.dumps(response.json(), ensure_ascii=False)
        print(f"| {title} | {response.status_code} | {text[:120]} |")