"""Окно Tkinter. Только собирает ввод и показывает ответ сервиса."""

import os
import queue
import threading
import tkinter as tk

from src.desktop.client import ApiClient, ApiError

# поле запроса, подпись, значение по умолчанию
FIELDS = [
    ("pickup_datetime", "Время посадки", "2015-01-15 14:30:00"),
    ("passenger_count", "Пассажиров", "1"),
    ("trip_distance", "Расстояние, мили", "2.5"),
    ("pickup_longitude", "Долгота посадки", "-73.9855"),
    ("pickup_latitude", "Широта посадки", "40.7580"),
    ("dropoff_longitude", "Долгота высадки", "-73.9772"),
    ("dropoff_latitude", "Широта высадки", "40.7527"),
    ("vendorid", "Перевозчик (1 или 2)", "2"),
]


class App(tk.Tk):
    def __init__(self, client):
        super().__init__()
        self.client = client
        self.results = queue.Queue()
        self.title("NYC Taxi: клиент сервиса")

        # поля ввода для /predict
        self.entries = {}
        row = 0
        for name, label, default in FIELDS:
            self.entries[name] = self.add_entry(row, label, default)
            row += 1
        self.group = self.add_entry(row, "Группа (1 карта, 2 наличные)", "1")
        self.limit = self.add_entry(row + 1, "Сколько признаков", "10")

        # четыре кнопки по числу методов
        self.buttons = []
        buttons_frame = tk.Frame(self)
        buttons_frame.grid(row=row + 2, column=0, columnspan=2, pady=8)
        for text, command in [
            ("Проверить сервер", self.on_health),
            ("Статистика группы", self.on_group),
            ("Топ признаков", self.on_top),
            ("Предсказать", self.on_predict),
        ]:
            button = tk.Button(buttons_frame, text=text, command=command)
            button.pack(side="left", padx=4)
            self.buttons.append(button)

        self.output = tk.Text(self, width=70, height=14, state="disabled")
        self.output.grid(row=row + 3, column=0, columnspan=2, padx=12)
        self.status = tk.Label(
            self, text="Готово", anchor="w", wraplength=560, justify="left"
        )
        self.status.grid(
            row=row + 4, column=0, columnspan=2, sticky="w", padx=12, pady=8
        )

        self.after(100, self.poll)

    def add_entry(self, row, label, default):
        tk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=12, pady=2)
        entry = tk.Entry(self, width=40)
        entry.insert(0, default)
        entry.grid(row=row, column=1, padx=12, pady=2)
        return entry

    # Значения из полей читаются здесь, в главном потоке.
    def on_health(self):
        self.send(self.client.health, ())

    def on_group(self):
        self.send(self.client.group_stats, (self.group.get(),))

    def on_top(self):
        self.send(self.client.top_features, (self.limit.get(),))

    def on_predict(self):
        fields = {}
        for name in self.entries:
            fields[name] = self.entries[name].get()
        self.send(self.client.predict, (fields,))

    def send(self, call, args):
        """Запускает запрос в отдельном потоке, чтобы окно не зависало."""
        for button in self.buttons:
            button.config(state="disabled")
        self.status.config(text="Запрос отправлен")
        self.show([])  # очищаем прошлый ответ
        threading.Thread(target=self.run, args=(call, args), daemon=True).start()

    def run(self, call, args):
        """Работает в потоке. Виджеты здесь не трогаем, результат кладём в очередь."""
        try:
            self.results.put(("ok", call(*args)))
        except ApiError as error:
            self.results.put(("error", str(error)))
        except Exception as error:  # noqa: BLE001
            self.results.put(("error", f"Ошибка клиента: {error}"))

    def poll(self):
        """Раз в 100 мс проверяет очередь и обновляет окно."""
        while not self.results.empty():
            kind, payload = self.results.get()
            for button in self.buttons:
                button.config(state="normal")
            if kind == "ok":
                self.show(payload)
                self.status.config(text="Готово")
            else:
                self.status.config(text=payload)
        self.after(100, self.poll)

    def show(self, payload):
        """Выводит ответ сервиса как есть: ключ и значение в строке."""
        if isinstance(payload, dict):
            payload = [payload]
        lines = []
        for item in payload:
            for key in item:
                lines.append(f"{key}: {item[key]}")
            lines.append("")
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", "\n".join(lines))
        self.output.config(state="disabled")


def main():
    client = ApiClient(os.getenv("API_URL", "http://127.0.0.1:8000"))
    App(client).mainloop()


if __name__ == "__main__":
    main()
