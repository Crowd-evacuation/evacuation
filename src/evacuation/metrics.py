"""Сбор метрик (участник 3)."""


class MetricsRecorder:
    """Записывает метрики на каждом шаге и итоговые метрики прогона."""

    def __init__(self):
        self.rows = []

    def record(self, model):
        """Записать метрики текущего шага (сколько осталось, вышло через каждый выход и т.д.)."""
        raise NotImplementedError

    def summary(self, model):
        """Итог прогона: T100, T95, среднее время выхода, неравномерность выходов, сообщения."""
        raise NotImplementedError
