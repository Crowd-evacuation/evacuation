"""Сбор метрик (участник 3).

Метрики прогона:
    t100, t95 — время (с), за которое вышли все люди и 95 % людей;
    mean_exit_time — среднее время выхода (с);
    exit_cv — неравномерность загрузки открытых выходов: коэффициент вариации
        (стандартное отклонение / среднее) числа вышедших через каждый выход;
    messages — сколько раз информаторы обратились к людям (model.messages_sent);
    radio — сколько сообщений информаторы передали друг другу по рации;
    max_density — наибольшая плотность людей (чел./м^2) за прогон, по окну 3 x 3 клетки.
Плюс тепловая карта: сколько шагов в каждой клетке кто-то стоял.
"""

import math

import numpy as np
from scipy import ndimage

CELL_AREA = 0.4 * 0.4   # площадь клетки, м^2
WINDOW = 3              # окно для плотности, клеток (3 x 3 = 1,44 м^2)


class MetricsRecorder:
    """Записывает метрики на каждом шаге и итоговые метрики прогона."""

    def __init__(self, model=None):
        """Создать пустой журнал. Если передана модель, сразу записать начальное состояние."""
        self.rows = []
        self.heatmap = None
        self.max_density = 0.0
        if model is not None:
            self.record(model)

    def record(self, model):
        """Записать метрики текущего шага (сколько осталось, вышло через каждый выход и т.д.)."""
        occupancy = np.zeros(model.grid.shape)
        for agent in model.agents:
            occupancy[agent.pos] = 1.0
        if self.heatmap is None:
            self.heatmap = np.zeros(model.grid.shape)
        self.heatmap += occupancy

        density = local_density(occupancy)
        self.max_density = max(self.max_density, density)

        row = {
            "step": model.step_count,
            "time": model.step_count * model.config["step_seconds"],
            "remaining": len(model.agents),
            "evacuated": len(model.evacuated),
            "max_density": density,
            "messages": model.messages_sent,
        }
        for exit_id, count in exit_counts(model).items():
            row[f"exit_{exit_id}"] = count
        self.rows.append(row)

    def summary(self, model):
        """Итог прогона: T100, T95, среднее время выхода, неравномерность выходов, сообщения."""
        dt = model.config["step_seconds"]
        n = len(model.evacuated) + len(model.agents)
        times = sorted(a.exit_time for a in model.evacuated)
        counts = exit_counts(model)
        open_counts = [c for e, c in counts.items() if e not in model.blocked]

        result = {
            "n_agents": n,
            "evacuated": len(model.evacuated),
            "steps": model.step_count,
            "t100": time_for_share(times, n, 1.0) * dt,
            "t95": time_for_share(times, n, 0.95) * dt,
            "mean_exit_time": float(np.mean(times)) * dt if times else math.nan,
            "exit_cv": coefficient_of_variation(open_counts),
            "messages": model.messages_sent,
            "radio": sum(i.radio_sent for i in model.informers),
            "max_density": self.max_density,
        }
        for exit_id, count in counts.items():
            result[f"exit_{exit_id}"] = count
        return result


def exit_counts(model):
    """Сколько людей вышло через каждый выход, {id выхода: число}, по всем выходам карты."""
    counts = {exit_id: 0 for exit_id in sorted(model.exits)}
    for agent in model.evacuated:
        counts[agent.exit_used] += 1
    return counts


def time_for_share(times, n, share):
    """Шаг, к которому вышла доля share из n людей; nan, если столько не вышло.

    Args:
        times: отсортированные шаги выхода вышедших людей.
        n: сколько всего было людей.
        share: доля, например 0.95.
    """
    need = math.ceil(share * n)
    if need == 0:
        return 0
    if len(times) < need:
        return math.nan
    return times[need - 1]


def coefficient_of_variation(values):
    """Стандартное отклонение, делённое на среднее; 0 для одного значения, nan для нулей."""
    if not values:
        return math.nan
    mean = float(np.mean(values))
    if mean == 0:
        return math.nan
    return float(np.std(values)) / mean


def local_density(occupancy):
    """Наибольшая плотность (чел./м^2) по скользящему окну WINDOW x WINDOW клеток."""
    if not occupancy.any():
        return 0.0
    people = ndimage.uniform_filter(occupancy, size=WINDOW, mode="constant") * WINDOW ** 2
    return float(people.max()) / (WINDOW ** 2 * CELL_AREA)
